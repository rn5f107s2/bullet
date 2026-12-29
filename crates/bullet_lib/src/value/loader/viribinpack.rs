use std::{
    fs::File,
    io::{BufReader, Read},
    sync::{
        Arc,
        mpsc::{self, SyncSender},
    },
};

use rand::Rng;

use crate::game::formats::bulletformat::ChessBoard;

use super::{DataLoader, rng::SimpleRand};

use viriformat::{
    chess::{
        board::{
            Board,
            movegen::{bishop_attacks, knight_attacks, pawn_attacks, rook_attacks},
        },
        chessmove::Move,
        piece::{Black, White},
        squareset::SquareSet,
        types::Square,
    },
    dataformat::{Filter, Game, WDL},
};

#[derive(Clone)]
pub enum ViriFilter {
    Builtin(Filter),
    Custom(fn(&Board, Move, i16, f32) -> bool),
}

impl From<Filter> for ViriFilter {
    fn from(value: Filter) -> Self {
        Self::Builtin(value)
    }
}

#[derive(Clone)]
pub struct ViriBinpackLoader {
    file_paths: Vec<String>,
    buffer_size: usize,
    threads: usize,
    filter: ViriFilter,
}

impl ViriBinpackLoader {
    pub fn new(path: &str, buffer_size_mb: usize, threads: usize, filter: impl Into<ViriFilter>) -> Self {
        Self::new_concat_multiple(&[path], buffer_size_mb, threads, filter)
    }

    pub fn new_concat_multiple(
        paths: &[&str],
        buffer_size_mb: usize,
        threads: usize,
        filter: impl Into<ViriFilter>,
    ) -> Self {
        Self {
            file_paths: paths.iter().map(|x| x.to_string()).collect(),
            buffer_size: buffer_size_mb * 1024 * 1024 / std::mem::size_of::<ChessBoard>() / 2,
            threads,
            filter: filter.into(),
        }
    }
}

impl DataLoader<ChessBoard> for ViriBinpackLoader {
    fn data_file_paths(&self) -> &[String] {
        &self.file_paths
    }

    fn count_positions(&self) -> Option<u64> {
        None
    }

    fn map_batches<F: FnMut(&[ChessBoard]) -> bool>(&self, _: usize, batch_size: usize, f: F) {
        match &self.filter {
            ViriFilter::Builtin(filter) => self.map_batches_fast(batch_size, f, filter),
            ViriFilter::Custom(_) => self.map_batches_compat(batch_size, f),
        }
    }
}

impl ViriBinpackLoader {
    /// Fast path for builtin filters.
    ///
    /// Games are never materialised as [`viriformat::dataformat::Game`] or
    /// [`viriformat::chess::board::Board`] objects: the reader hands out raw
    /// blocks of bytes with the game boundaries already marked, and worker
    /// threads replay each game directly on the packed piece data, emitting
    /// [`ChessBoard`]s. This skips all of the Zobrist/threat/history
    /// bookkeeping that `Board` maintains, as well as the piece-list
    /// re-derivation that `ChessBoard::from_raw` performs.
    fn map_batches_fast<F: FnMut(&[ChessBoard]) -> bool>(&self, batch_size: usize, mut f: F, filter: &Filter) {
        let fast_filter = Arc::new(FastFilter::from(filter));
        let buffer_size = self.buffer_size;

        // stage 1: read the files in large blocks, scanning for game boundaries
        let (block_tx, block_rx) = mpsc::sync_channel::<Arc<Block>>(2 * self.threads);

        let file_paths = self.file_paths.clone();
        std::thread::spawn(move || {
            'dataloading: loop {
                for file_path in &file_paths {
                    if !read_file_blocks(file_path, &block_tx) {
                        break 'dataloading;
                    }
                }
            }
        });

        // stage 2: replay the games and emit the positions that pass the filter
        let (slab_tx, slab_rx) = mpsc::sync_channel::<Vec<ChessBoard>>(4 * self.threads);
        let block_rx = Arc::new(std::sync::Mutex::new(block_rx));

        for _ in 0..self.threads {
            let block_rx = block_rx.clone();
            let slab_tx = slab_tx.clone();
            let fast_filter = fast_filter.clone();

            std::thread::spawn(move || {
                let mut slab: Vec<ChessBoard> = Vec::with_capacity(SLAB_LEN);

                loop {
                    // note: at most one worker is ever blocked inside `recv`,
                    // and the lock is released as soon as a block arrives, so
                    // this distributes work without starving any worker
                    let block = block_rx.lock().unwrap().recv();

                    match block {
                        Ok(block) => {
                            for &(start, end) in &block.games {
                                convert_game(&block.data[start as usize..end as usize], &mut slab, &fast_filter);

                                if slab.len() >= SLAB_LEN {
                                    if slab_tx.send(slab).is_err() {
                                        return;
                                    }

                                    slab = Vec::with_capacity(SLAB_LEN);
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }

                if !slab.is_empty() {
                    let _ = slab_tx.send(slab);
                }
            });
        }

        // the originals are only needed by the threads above
        drop(block_rx);
        drop(slab_tx);

        // stage 3: fill, shuffle, and hand off the shuffle buffers
        let (buffer_tx, buffer_rx) = mpsc::sync_channel::<Vec<ChessBoard>>(1);

        std::thread::spawn(move || {
            let mut buffer = Vec::new();
            buffer.reserve_exact(buffer_size);

            'dataloading: for slab in slab_rx {
                let mut offset = 0;

                while offset < slab.len() {
                    let take = (buffer_size - buffer.len()).min(slab.len() - offset);
                    buffer.extend_from_slice(&slab[offset..offset + take]);
                    offset += take;

                    if buffer.len() == buffer_size {
                        shuffle(&mut buffer);

                        if buffer_tx.send(buffer).is_err() {
                            break 'dataloading;
                        }

                        buffer = Vec::new();
                        buffer.reserve_exact(buffer_size);
                    }
                }
            }
        });

        'dataloading: while let Ok(shuffle_buffer) = buffer_rx.recv() {
            for batch in shuffle_buffer.chunks(batch_size) {
                if f(batch) {
                    break 'dataloading;
                }
            }
        }

        // Dropping `buffer_rx` unblocks the shuffler, which unblocks the
        // workers, which in turn unblocks the reader.
    }

    /// Compatibility path for custom filters, which require a fully replayed
    /// [`Board`] to be handed to the user's callback.
    fn map_batches_compat<F: FnMut(&[ChessBoard]) -> bool>(&self, batch_size: usize, mut f: F) {
        let mut shuffle_buffer = Vec::new();
        shuffle_buffer.reserve_exact(self.buffer_size);

        let file_paths = self.file_paths.clone();
        let buffer_size = self.buffer_size;

        let (sender, receiver) = mpsc::sync_channel::<Game>(256);
        let (msg_sender, msg_receiver) = mpsc::sync_channel::<bool>(1);

        std::thread::spawn(move || {
            'dataloading: loop {
                for file_path in &file_paths {
                    let mut reader = BufReader::new(File::open(file_path.as_str()).unwrap());

                    while let Ok(game) = Game::deserialise_from(&mut reader, Vec::new()) {
                        if msg_receiver.try_recv().unwrap_or(false) || sender.send(game).is_err() {
                            break 'dataloading;
                        }
                    }
                }
            }
        });

        let (game_sender, game_receiver) = mpsc::sync_channel::<Vec<ChessBoard>>(4 * self.threads);
        let (game_msg_sender, game_msg_receiver) = mpsc::sync_channel::<bool>(1);

        let threads = self.threads;
        let filter = self.filter.clone();

        std::thread::spawn(move || {
            let mut reusable = Vec::new();
            'dataloading: while let Ok(game) = receiver.recv() {
                if game_msg_receiver.try_recv().unwrap_or(false) {
                    msg_sender.send(true).unwrap();
                    break 'dataloading;
                }

                reusable.push(game);

                if reusable.len() % (8192 * threads) == 0 {
                    convert_buffer(threads, &game_sender, &reusable, &filter);
                    reusable.clear();
                }
            }
        });

        let (buffer_sender, buffer_receiver) = mpsc::sync_channel::<Vec<ChessBoard>>(0);
        let (buffer_msg_sender, buffer_msg_receiver) = mpsc::sync_channel::<bool>(1);

        std::thread::spawn(move || {
            'dataloading: while let Ok(game) = game_receiver.recv() {
                if buffer_msg_receiver.try_recv().unwrap_or(false) {
                    game_msg_sender.send(true).unwrap();
                    break 'dataloading;
                }

                if shuffle_buffer.len() + game.len() < shuffle_buffer.capacity() {
                    shuffle_buffer.extend_from_slice(&game);
                } else {
                    let diff = shuffle_buffer.capacity() - shuffle_buffer.len();
                    if diff > 0 {
                        shuffle_buffer.extend_from_slice(&game[..diff]);
                    }

                    shuffle(&mut shuffle_buffer);

                    if buffer_msg_receiver.try_recv().unwrap_or(false) || buffer_sender.send(shuffle_buffer).is_err() {
                        game_msg_sender.send(true).unwrap();
                        break 'dataloading;
                    }

                    shuffle_buffer = Vec::new();
                    shuffle_buffer.reserve_exact(buffer_size);
                    shuffle_buffer.extend_from_slice(&game[diff..]);
                }
            }
        });

        'dataloading: while let Ok(shuffle_buffer) = buffer_receiver.recv() {
            for batch in shuffle_buffer.chunks(batch_size) {
                let should_break = f(batch);

                if should_break {
                    buffer_msg_sender.send(true).unwrap();
                    break 'dataloading;
                }
            }
        }

        drop(buffer_receiver);
    }
}

/// Size of the blocks read from disk by the reader thread.
const BLOCK_SIZE: usize = 8 << 20;

/// Number of positions in a single unit of work handed from the conversion
/// workers to the shuffle buffer thread.
const SLAB_LEN: usize = 16384;

const EP_FLAG: u16 = 0b0100_0000_0000_0000;
const CASTLE_FLAG: u16 = 0b1000_0000_0000_0000;
const PROMO_FLAG: u16 = 0b1100_0000_0000_0000;

const WDL_DRAW: u8 = 1;
const WDL_WIN: u8 = 2;

/// A block of raw bytes read from a data file, along with the byte ranges of
/// the complete games it contains. A game is serialised as a 32-byte
/// marlinformat header, followed by 4 bytes per move, followed by a 4-byte
/// null terminator.
struct Block {
    data: Vec<u8>,
    games: Vec<(u32, u32)>,
}

/// Reads one file in large blocks, splitting it into games at the 4-byte null
/// terminators. Returns `false` if the downstream channel was closed.
fn read_file_blocks(path: &str, tx: &SyncSender<Arc<Block>>) -> bool {
    let mut file = File::open(path).unwrap_or_else(|e| panic!("Failed to open data file [{path}]: {e}"));

    // the bytes of a game that straddles a block boundary
    let mut carry: Vec<u8> = Vec::new();

    loop {
        let mut data = vec![0u8; BLOCK_SIZE];
        let mut filled = 0;

        while filled < BLOCK_SIZE {
            match file.read(&mut data[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => panic!("Failed to read from data file [{path}]: {e}"),
            }
        }

        // end of file; any partial trailing game is discarded
        if filled == 0 {
            return true;
        }

        data.truncate(filled);

        if !scan_block(&mut carry, data, tx) {
            return false;
        }
    }
}

/// Splits a freshly-read block into games, completing any game carried over
/// from the previous block. Returns `false` if the downstream channel was
/// closed.
fn scan_block(carry: &mut Vec<u8>, mut data: Vec<u8>, tx: &SyncSender<Arc<Block>>) -> bool {
    let mut games: Vec<(u32, u32)> = Vec::new();
    let mut start = 0;

    // complete the carried-over game, if any
    if !carry.is_empty() {
        // the terminator lies at least 32 bytes into the game, at a position
        // aligned to 4 bytes relative to the game start
        let first = 32usize.saturating_sub(carry.len());

        match find_terminator(&data, first) {
            Some(t) => {
                carry.extend_from_slice(&data[..t + 4]);

                let len = carry.len() as u32;
                let block = Block { data: std::mem::take(carry), games: vec![(0, len)] };

                if tx.send(Arc::new(block)).is_err() {
                    return false;
                }

                start = t + 4;
            }
            None => {
                carry.extend_from_slice(&data);
                return true;
            }
        }
    }

    // scan for the remaining complete games
    let mut cursor = start + 32;
    while let Some(t) = find_terminator(&data, cursor) {
        games.push((start as u32, (t + 4) as u32));
        start = t + 4;
        cursor = start + 32;
    }

    // any trailing bytes belong to a game that continues in the next block
    if start < data.len() {
        carry.extend_from_slice(&data[start..]);
        data.truncate(start);
    }

    if games.is_empty() {
        return true;
    }

    tx.send(Arc::new(Block { data, games })).is_ok()
}

/// Finds the first run of 4 zero bytes at a 4-byte-aligned position in
/// `data[from..]`. Because moves are 4 bytes and are never zero, such a run
/// can only be a game terminator.
fn find_terminator(data: &[u8], from: usize) -> Option<usize> {
    let mut t = from;

    while t + 8 <= data.len() {
        let word = u64::from_le_bytes(data[t..t + 8].try_into().unwrap());

        if word & 0xFFFF_FFFF == 0 {
            return Some(t);
        } else if word >> 32 == 0 {
            return Some(t + 4);
        }

        t += 8;
    }

    while t + 4 <= data.len() {
        if u32::from_le_bytes(data[t..t + 4].try_into().unwrap()) == 0 {
            return Some(t);
        }

        t += 4;
    }

    None
}

/// Replays a single game from its raw serialised bytes, pushing the positions
/// that pass `filter` onto `out`.
fn convert_game(bytes: &[u8], out: &mut Vec<ChessBoard>, filter: &FastFilter) {
    if bytes.len() < 36 {
        return;
    }

    let header: &[u8; 32] = (&bytes[..32]).try_into().unwrap();
    let wdl = header[30];
    let mut board = Replay::from_header(header);
    let mut rng = rand::rng();

    let moves_end = bytes.len() - 4;
    let mut offset = 32;

    while offset < moves_end {
        let mv = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
        let eval = i16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]]);

        if !filter.should_filter(mv, eval, &board, wdl, &mut rng) {
            out.push(board.emit(eval, wdl));
        }

        board.apply(mv);
        offset += 4;
    }
}

/// A reimplementation of [`viriformat::dataformat::Filter::should_filter`]
/// that operates directly on the replayed packed data.
#[derive(Clone)]
struct FastFilter {
    min_ply: u32,
    min_pieces: u32,
    max_eval: u32,
    filter_tactical: bool,
    filter_check: bool,
    filter_castling: bool,
    random_fen_skipping: bool,
    random_fen_skip_probability: f64,
    wdl_filtered: bool,
    wdl_model_params_a: [f64; 4],
    wdl_model_params_b: [f64; 4],
    material_min: u32,
    material_max: u32,
    mom_target: u32,
    wdl_heuristic_scale: f64,
    max_eval_incorrectness: u32,
}

impl From<&Filter> for FastFilter {
    fn from(filter: &Filter) -> Self {
        Self {
            min_ply: filter.min_ply,
            min_pieces: filter.min_pieces,
            max_eval: filter.max_eval,
            filter_tactical: filter.filter_tactical,
            filter_check: filter.filter_check,
            filter_castling: filter.filter_castling,
            random_fen_skipping: filter.random_fen_skipping,
            random_fen_skip_probability: filter.random_fen_skip_probability,
            wdl_filtered: filter.wdl_filtered,
            wdl_model_params_a: filter.wdl_model_params_a,
            wdl_model_params_b: filter.wdl_model_params_b,
            material_min: filter.material_min,
            material_max: filter.material_max,
            mom_target: filter.mom_target,
            wdl_heuristic_scale: filter.wdl_heuristic_scale,
            max_eval_incorrectness: filter.max_eval_incorrectness,
        }
    }
}

impl FastFilter {
    /// Mirrors `viriformat::dataformat::Filter::should_filter`, including the
    /// order in which the RNG is consulted.
    fn should_filter(&self, mv: u16, eval: i16, board: &Replay, wdl: u8, rng: &mut impl Rng) -> bool {
        if board.ply < self.min_ply as usize {
            return true;
        }
        if (eval.unsigned_abs() as u32) >= self.max_eval {
            return true;
        }
        if board.occ.count_ones() < self.min_pieces {
            return true;
        }
        if self.filter_tactical && board.is_tactical(mv) {
            return true;
        }
        if self.filter_check && board.in_check() {
            return true;
        }
        // note: a promotion sets the castle bit as well as the ep bit, and
        // viriformat's `is_castle` requires the ep bit to be clear
        if self.filter_castling && mv & CASTLE_FLAG == CASTLE_FLAG && mv & EP_FLAG == 0 {
            return true;
        }
        if self.random_fen_skipping && rng.random_bool(self.random_fen_skip_probability) {
            return true;
        }
        if self.wdl_filtered && rng.random_bool(1.0 - self.result_chance(board.material_count(), i32::from(eval), wdl))
        {
            return true;
        }
        if self.max_eval_incorrectness != u32::MAX {
            // if the game was a draw, prune evals that are too far away from a draw.
            if wdl == WDL_DRAW && (eval.unsigned_abs() as u32) > self.max_eval_incorrectness {
                return true;
            }
            // otherwise, if the winner's eval drops too low, prune.
            let eval = i32::from(eval);
            let winner_pov_eval = if wdl == WDL_WIN { eval } else { -eval };
            // clamp winner_pov_eval down to 0, check size.
            if winner_pov_eval.min(0).unsigned_abs() > self.max_eval_incorrectness {
                // too high for the losing side.
                return true;
            }
        }
        false
    }

    fn wdl_model(&self, material: u32, eval: i32) -> (f64, f64, f64) {
        let m = (material.clamp(self.material_min, self.material_max) as f64) / (self.mom_target as f64);

        let p_as = &self.wdl_model_params_a;
        let p_bs = &self.wdl_model_params_b;

        let a = p_as[0].mul_add(m, p_as[1]).mul_add(m, p_as[2]).mul_add(m, p_as[3]);
        let b = p_bs[0].mul_add(m, p_bs[1]).mul_add(m, p_bs[2]).mul_add(m, p_bs[3]);

        let b = b * self.wdl_heuristic_scale;

        let x = eval as f64;
        let w = 1.0 / (1.0 + f64::exp((a - x) / b));
        let l = 1.0 / (1.0 + f64::exp((a + x) / b));
        let d = (1.0 - w - l).max(0.0); // avoid negative draw due to float precision.

        (w, d, l)
    }

    fn result_chance(&self, material: u32, eval: i32, wdl: u8) -> f64 {
        let (win, draw, loss) = self.wdl_model(material, eval);
        match wdl {
            WDL_WIN => win,
            WDL_DRAW => draw,
            _ => loss,
        }
    }
}

/// The minimal board state required to replay a game and convert its positions
/// to [`ChessBoard`]s: the occupancy, the packed piece codes, the piece-type
/// bitboards, and the side to move. Unlike [`viriformat::chess::board::Board`],
/// no Zobrist keys, threat maps, or undo history are maintained.
struct Replay {
    occ: u64,
    /// Piece codes per square, in marlinformat packing: `type | colour << 3`,
    /// with the special code 6 denoting an unmoved rook. Zero means empty.
    nib: [u8; 64],
    /// Bitboards in bulletformat order: white, black, pawn, knight, bishop,
    /// rook, queen, king.
    bbs: [u64; 8],
    stm_black: bool,
    ply: usize,
}

impl Replay {
    /// `bytes` is the 32-byte marlinformat header of a game.
    fn from_header(bytes: &[u8; 32]) -> Self {
        let occ = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let mut nib = [0u8; 64];
        let mut bbs = [0u64; 8];
        let mut rest = occ;
        let mut i = 0;

        while rest != 0 {
            let sq = rest.trailing_zeros() as usize;
            let code = if i % 2 == 0 { bytes[8 + i / 2] & 0xF } else { bytes[8 + i / 2] >> 4 };
            rest &= rest - 1;
            i += 1;

            // piece type codes are 0..=5, with 6 denoting an unmoved rook
            let ty = match code & 0x7 {
                6 => 3,
                ty @ 0..=5 => ty,
                _ => {
                    // invalid piece code; treat the square as empty
                    continue;
                }
            };

            nib[sq] = code;
            bbs[(code >> 3) as usize] |= 1 << sq;
            bbs[2 + ty as usize] |= 1 << sq;
        }

        let stm_black = bytes[24] >> 7 != 0;
        let fullmove = u16::from_le_bytes([bytes[26], bytes[27]]);

        Self { occ, nib, bbs, stm_black, ply: (fullmove as usize).saturating_sub(1) * 2 + usize::from(stm_black) }
    }

    /// Applies a raw encoded move.
    fn apply(&mut self, mv: u16) {
        let flags = mv & 0b1100_0000_0000_0000;
        let from = (mv & 0b11_1111) as usize;
        let to = ((mv >> 6) & 0b11_1111) as usize;
        let piece = self.nib[from];
        let stm_black = self.stm_black;

        // a promotion encodes its flag bits together with the promotion piece,
        // so the flags must be matched exactly
        let is_castle = flags == CASTLE_FLAG;
        let cap_sq = if !is_castle && flags == EP_FLAG { if stm_black { to + 8 } else { to - 8 } } else { to };

        // castling is encoded as the king capturing its own rook, which is not
        // a capture for filtering purposes and must not be cleared
        if !is_castle && (self.occ >> cap_sq) & 1 != 0 {
            let captured = self.nib[cap_sq];
            self.occ &= !(1 << cap_sq);
            self.bbs[(captured >> 3) as usize] &= !(1 << cap_sq);
            self.bbs[2 + (if captured & 7 == 6 { 3 } else { captured & 7 }) as usize] &= !(1 << cap_sq);
            self.nib[cap_sq] = 0;
        }

        if is_castle {
            let kingside = (to & 7) > (from & 7);
            let (king_to, rook_to) = match (stm_black, kingside) {
                (false, true) => (6, 5),
                (false, false) => (2, 3),
                (true, true) => (62, 61),
                (true, false) => (58, 59),
            };

            // king: from -> king_to
            self.occ = self.occ & !(1 << from) | (1 << king_to);
            self.bbs[(piece >> 3) as usize] = self.bbs[(piece >> 3) as usize] & !(1 << from) | (1 << king_to);
            self.bbs[7] = self.bbs[7] & !(1 << from) | (1 << king_to);
            self.nib[king_to] = piece;
            self.nib[from] = 0;

            // rook: to -> rook_to
            let rook = self.nib[to];
            self.occ = self.occ & !(1 << to) | (1 << rook_to);
            self.bbs[(rook >> 3) as usize] = self.bbs[(rook >> 3) as usize] & !(1 << to) | (1 << rook_to);
            self.bbs[5] = self.bbs[5] & !(1 << to) | (1 << rook_to);
            self.nib[rook_to] = 3 | (rook & 8); // the rook has now moved
            self.nib[to] = 0;
        } else if flags == PROMO_FLAG {
            let promo_ty = (((mv >> 12) & 0b11) + 1) as u8; // 1..=4

            self.occ = self.occ & !(1 << from) | (1 << to);
            self.bbs[(piece >> 3) as usize] = self.bbs[(piece >> 3) as usize] & !(1 << from) | (1 << to);
            self.bbs[2] &= !(1 << from);
            self.bbs[2 + promo_ty as usize] |= 1 << to;
            self.nib[to] = promo_ty | (piece & 8);
            self.nib[from] = 0;
        } else {
            self.occ = self.occ & !(1 << from) | (1 << to);
            self.bbs[(piece >> 3) as usize] = self.bbs[(piece >> 3) as usize] & !(1 << from) | (1 << to);
            let ty = if piece & 7 == 6 { 3 } else { piece & 7 };
            self.bbs[2 + ty as usize] = self.bbs[2 + ty as usize] & !(1 << from) | (1 << to);
            self.nib[to] = if piece & 7 == 6 { 3 | (piece & 8) } else { piece };
            self.nib[from] = 0;
        }

        self.stm_black = !stm_black;
        self.ply += 1;
    }

    /// Whether the side to move is in check. Only computed when the filter
    /// requires it.
    fn in_check(&self) -> bool {
        let (ksq, opp) = if self.stm_black {
            ((self.bbs[1] & self.bbs[7]).trailing_zeros() as usize, self.bbs[0])
        } else {
            ((self.bbs[0] & self.bbs[7]).trailing_zeros() as usize, self.bbs[1])
        };

        let their_pawns = opp & self.bbs[2];
        let their_knights = opp & self.bbs[3];
        let their_diags = opp & (self.bbs[4] | self.bbs[6]);
        let their_orthos = opp & (self.bbs[5] | self.bbs[6]);
        let blockers = SquareSet::from_inner(self.occ);
        let ksq = Square::new(ksq as u8).unwrap();
        let kbb = SquareSet::from_inner(1 << ksq.inner());

        let pawn_attackers =
            if self.stm_black { pawn_attacks::<Black>(kbb).inner() } else { pawn_attacks::<White>(kbb).inner() };

        (pawn_attackers & their_pawns) != 0
            || (knight_attacks(ksq).inner() & their_knights) != 0
            || (bishop_attacks(ksq, blockers).inner() & their_diags) != 0
            || (rook_attacks(ksq, blockers).inner() & their_orthos) != 0
    }

    /// Mirrors `viriformat::chess::board::Board::is_tactical`.
    fn is_tactical(&self, mv: u16) -> bool {
        let flags = mv & 0b1100_0000_0000_0000;

        // castling is encoded as the king capturing its own rook, which does
        // not count as a capture
        if flags == CASTLE_FLAG {
            return false;
        }

        if flags == PROMO_FLAG || flags == EP_FLAG {
            return true;
        }

        let to = ((mv >> 6) & 0b11_1111) as usize;
        (self.occ >> to) & 1 != 0
    }

    /// Mirrors `viriformat::chess::board::Board::material_count`.
    fn material_count(&self) -> u32 {
        self.bbs[2].count_ones()
            + 3 * (self.bbs[3].count_ones() + self.bbs[4].count_ones())
            + 5 * self.bbs[5].count_ones()
            + 9 * self.bbs[6].count_ones()
    }

    /// Converts the current position into a [`ChessBoard`], matching what
    /// `viriformat`'s `Board::to_bulletformat` + `ChessBoard::from_raw` would
    /// produce.
    fn emit(&self, eval: i16, wdl: u8) -> ChessBoard {
        let mut occ;
        let mut pcs = [0u8; 16];
        let ksq;
        let opp_ksq;

        if !self.stm_black {
            occ = self.occ;
            let mut rest = occ;
            let mut i = 0;

            while rest != 0 {
                let sq = rest.trailing_zeros() as usize;
                let code = self.nib[sq];
                let ty = if code & 7 == 6 { 3 } else { code & 7 };
                pcs[i / 2] |= (ty | (code & 8)) << (4 * (i & 1));
                rest &= rest - 1;
                i += 1;
            }

            ksq = (self.bbs[0] & self.bbs[7]).trailing_zeros() as u8;
            opp_ksq = (self.bbs[1] & self.bbs[7]).trailing_zeros() as u8 ^ 56;
        } else {
            // mirror the ranks and flip the colours so that "white" is the
            // side to move, matching `ChessBoard::from_raw`
            occ = 0;
            let mut i = 0;

            for rank in (0..8usize).rev() {
                for file in 0..8usize {
                    let sq = rank * 8 + file;

                    if (self.occ >> sq) & 1 != 0 {
                        let code = self.nib[sq];
                        let ty = if code & 7 == 6 { 3 } else { code & 7 };
                        pcs[i / 2] |= (ty | ((code & 8) ^ 8)) << (4 * (i & 1));
                        occ |= 1 << (sq ^ 56);
                        i += 1;
                    }
                }
            }

            ksq = ((self.bbs[1] & self.bbs[7]).trailing_zeros() as u8) ^ 56;
            opp_ksq = (self.bbs[0] & self.bbs[7]).trailing_zeros() as u8;
        }

        let score = if self.stm_black { -eval } else { eval };
        let result = if self.stm_black { 2 - wdl } else { wdl };

        ChessBoard { occ, pcs, score, result, ksq, opp_ksq, extra: [0; 3] }
    }
}

fn convert_buffer(threads: usize, sender: &SyncSender<Vec<ChessBoard>>, games: &[Game], filter: &ViriFilter) {
    let chunk_size = games.len().div_ceil(threads);

    std::thread::scope(|s| {
        for chunk in games.chunks(chunk_size) {
            let this_sender = sender.clone();
            s.spawn(move || {
                let mut buffer = Vec::new();

                for game in chunk {
                    parse_into_buffer(game, &mut buffer, filter);
                }

                this_sender.send(buffer)
            });
        }
    });
}

fn parse_into_buffer(game: &Game, buffer: &mut Vec<ChessBoard>, filter: &ViriFilter) {
    match filter {
        ViriFilter::Builtin(filter) => {
            game.splat_to_bulletformat(
                |board| {
                    buffer.push(board);
                    Ok(())
                },
                filter,
            )
            .unwrap();
        }
        ViriFilter::Custom(filter) => {
            game.splat_to_bulletformat_with_filter_callback(
                |board| {
                    buffer.push(board);
                    Ok(())
                },
                |mv, eval, board, wdl, _| {
                    !filter(
                        board,
                        mv,
                        eval as i16,
                        match wdl {
                            WDL::Win => 1.0,
                            WDL::Draw => 0.5,
                            WDL::Loss => 0.0,
                        },
                    )
                },
            )
            .unwrap();
        }
    }
}

fn shuffle(data: &mut [ChessBoard]) {
    let mut rng = SimpleRand::with_seed();

    for i in (0..data.len()).rev() {
        let idx = rng.rng() as usize % (i + 1);
        data.swap(idx, i);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Deterministic xorshift RNG for the tests (`SimpleRand` cannot be
    /// seeded directly).
    struct TestRand(u64);

    impl TestRand {
        fn rng(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Plays random legal moves from the start position to build a game.
    fn random_game(seed: u64, max_moves: usize) -> Game {
        let mut rng = TestRand(seed);
        let mut game = Game::new(&Board::default());
        let mut board = Board::default();

        loop {
            let moves = board.legal_moves();

            if moves.is_empty() || game.len() >= max_moves {
                break;
            }

            let mv = moves[(rng.rng() as usize) % moves.len()];
            let eval = (rng.rng() % 2000) as i16 - 1000;
            game.add_move(mv, eval);
            board.make_move_simple(mv);
        }

        game.set_outcome(match rng.rng() % 3 {
            0 => viriformat::chess::board::GameOutcome::WhiteWin(viriformat::chess::board::WinType::Adjudication),
            1 => viriformat::chess::board::GameOutcome::BlackWin(viriformat::chess::board::WinType::Adjudication),
            _ => viriformat::chess::board::GameOutcome::Draw(viriformat::chess::board::DrawType::Adjudication),
        });

        game
    }

    /// Checks that the direct conversion produces exactly the same positions
    /// as going through viriformat's `Board`.
    fn check_conversion_matches(game: &Game, filter: &Filter) {
        let mut bytes = Vec::new();
        game.serialise_into(&mut bytes).unwrap();

        let mut fast = Vec::new();
        convert_game(&bytes, &mut fast, &FastFilter::from(filter));

        let mut reference = Vec::new();
        game.splat_to_bulletformat(
            |board| {
                reference.push(board);
                Ok(())
            },
            filter,
        )
        .unwrap();

        assert_eq!(fast.len(), reference.len(), "position count mismatch");
        assert_eq!(fast, reference);
    }

    fn tactical_filter() -> Filter {
        Filter {
            min_ply: 16,
            min_pieces: 4,
            max_eval: 31339,
            filter_tactical: true,
            filter_check: true,
            filter_castling: false,
            max_eval_incorrectness: u32::MAX,
            random_fen_skipping: false,
            random_fen_skip_probability: 0.0,
            wdl_filtered: false,
            wdl_model_params_a: [0.0; 4],
            wdl_model_params_b: [0.0; 4],
            material_min: 17,
            material_max: 78,
            mom_target: 58,
            wdl_heuristic_scale: 1.5,
        }
    }

    #[test]
    fn conversion_matches_viriformat() {
        let filters = [
            Filter::UNRESTRICTED,
            tactical_filter(),
            Filter {
                max_eval_incorrectness: 300,
                min_ply: 8,
                min_pieces: 2,
                filter_castling: true,
                ..Filter::UNRESTRICTED
            },
        ];

        for i in 0..64 {
            let game = random_game(0x1000 + i, 160);

            for filter in &filters {
                check_conversion_matches(&game, filter);
            }
        }
    }

    #[test]
    fn reader_splits_games_correctly() {
        let mut bytes = Vec::new();
        let mut game_lengths = Vec::new();

        for i in 0..100 {
            let game = random_game(0x2000 + i, 200);
            game_lengths.push(game.len());
            game.serialise_into(&mut bytes).unwrap();
        }

        let path = "/tmp/bullet_vf_reader_test.vf";
        std::fs::write(path, &bytes).unwrap();

        let (tx, rx) = mpsc::sync_channel::<Arc<Block>>(16);
        let handle = std::thread::spawn(move || read_file_blocks(path, &tx));

        let mut found = Vec::new();
        for block in rx {
            for &(start, end) in &block.games {
                let game =
                    Game::deserialise_from(&mut Cursor::new(&block.data[start as usize..end as usize]), Vec::new())
                        .unwrap();
                found.push(game.len());
            }
        }

        handle.join().unwrap();
        assert_eq!(found.len(), game_lengths.len());
        assert_eq!(found, game_lengths);
    }

    #[test]
    fn end_to_end_loader_matches_reference() {
        let filter = Filter::UNRESTRICTED;
        // the loader with a 1 MB buffer shuffles in chunks of this many positions
        let buffer_size = 1024 * 1024 / std::mem::size_of::<ChessBoard>() / 2;

        let mut bytes = Vec::new();
        let mut all_positions = Vec::new();

        for i in 0..512 {
            let game = random_game(0x3000 + i, 200);
            game.splat_to_bulletformat(
                |board| {
                    all_positions.push(board);
                    Ok(())
                },
                &filter,
            )
            .unwrap();
            game.serialise_into(&mut bytes).unwrap();
        }

        let path = "/tmp/bullet_vf_e2e_test.vf";
        std::fs::write(path, &bytes).unwrap();

        let sort_key = |boards: &mut Vec<ChessBoard>| {
            boards.sort_by_key(|b| (b.occ, b.pcs, b.score, b.result, b.ksq, b.opp_ksq, b.extra));
        };

        // With a single worker the positions enter the shuffle buffers in file
        // order, so the first full shuffle buffer must be a permutation of the
        // first `buffer_size` positions of the file.
        let mut first_buffer = all_positions[..buffer_size].to_vec();
        sort_key(&mut first_buffer);

        let loader = ViriBinpackLoader::new(path, 1, 1, filter.clone());
        let mut fast = Vec::new();
        loader.map_batches(0, 128, |batch| {
            fast.extend_from_slice(batch);
            fast.len() >= buffer_size
        });
        assert_eq!(fast.len(), buffer_size);
        sort_key(&mut fast);
        assert_eq!(fast, first_buffer);

        let loader = ViriBinpackLoader::new(path, 1, 1, ViriFilter::Custom(|_, _, _, _| true));
        let mut compat = Vec::new();
        loader.map_batches(0, 128, |batch| {
            compat.extend_from_slice(batch);
            compat.len() >= buffer_size
        });
        assert_eq!(compat.len(), buffer_size);
        sort_key(&mut compat);
        assert_eq!(compat, first_buffer);

        // With multiple workers, slabs from successive passes over the files
        // can be interleaved, so only the total count and the validity of the
        // positions can be checked. The whole file is streamed repeatedly, so
        // comparing against the deduplicated full position set is enough.
        let loader = ViriBinpackLoader::new(path, 1, 4, filter.clone());
        let mut multi = Vec::new();
        loader.map_batches(0, 128, |batch| {
            multi.extend_from_slice(batch);
            multi.len() >= all_positions.len()
        });
        // batches are handed out in units of 128, so the count can overshoot
        assert!(multi.len() >= all_positions.len() && multi.len() < all_positions.len() + 128);

        // every collected position must be a real position from the file
        let key = |b: &ChessBoard| (b.occ, b.pcs, b.score, b.result, b.ksq, b.opp_ksq, b.extra);
        let valid: std::collections::HashSet<_> = all_positions.iter().map(&key).collect();
        assert!(
            multi.iter().all(|b| valid.contains(&key(b))),
            "loader emitted a position that is not in the source file"
        );
    }

    /// Throughput comparison between the fast and compat paths with the filter
    /// used by `examples/progression/1_simple.rs`. Run with:
    /// `cargo test -p bullet_lib --release -- viribinpack::tests::loader_throughput --ignored --nocapture`
    #[test]
    #[ignore]
    fn loader_throughput() {
        let example_filter = Filter {
            min_ply: 23,
            min_pieces: 4,
            max_eval: 32000,
            filter_tactical: true,
            filter_check: true,
            filter_castling: false,
            max_eval_incorrectness: u32::MAX,
            random_fen_skipping: true,
            random_fen_skip_probability: 0.90,
            wdl_filtered: false,
            wdl_model_params_a: [0.0; 4],
            wdl_model_params_b: [0.0; 4],
            material_min: 1,
            material_max: 100000,
            mom_target: 58,
            wdl_heuristic_scale: 1.5,
        };

        // write ~512 MiB of games
        let path = "/tmp/bullet_vf_bench.vf";
        let mut bytes = std::fs::File::create(path).unwrap();
        let mut total_bytes = 0u64;
        let mut seed = 0x9000;
        while total_bytes < 512 * 1024 * 1024 {
            let game = random_game(seed, 200);
            let mut buf = Vec::new();
            game.serialise_into(&mut buf).unwrap();
            std::io::Write::write_all(&mut bytes, &buf).unwrap();
            total_bytes += buf.len() as u64;
            seed += 1;
        }
        drop(bytes);
        let file_len = std::fs::metadata(path).unwrap().len();

        for (name, loader) in [
            ("fast  ", ViriBinpackLoader::new(path, 512, 8, example_filter.clone())),
            (
                "compat",
                ViriBinpackLoader::new(
                    path,
                    512,
                    8,
                    ViriFilter::Custom(|board, mv, eval, _wdl| {
                        // mirrors the builtin filter (minus random skipping,
                        // which is applied below with the same probability)
                        board.ply() >= 23
                            && board.pieces.occupied().count() >= 4
                            && eval.unsigned_abs() < 32000
                            && !board.is_tactical(mv)
                            && !board.in_check()
                            && (super::super::rng::SimpleRand::with_seed().rng() % 10) != 0
                    }),
                ),
            ),
        ] {
            let start = std::time::Instant::now();
            let mut positions = 0u64;
            loader.map_batches(0, 16384, |batch| {
                positions += batch.len() as u64;
                positions >= 4_000_000
            });
            let elapsed = start.elapsed();
            println!(
                "{name}: {positions} positions in {elapsed:?} -> {:.2}M pos/s ({file_len} byte file)",
                positions as f64 / elapsed.as_secs_f64() / 1e6
            );
        }
    }
}
