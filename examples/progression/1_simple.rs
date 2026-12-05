use bullet_lib::{
    game::inputs::Chess768,
    nn::optimiser::AdamW,
    nn::optimiser::AdamWParams,
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder},
};

use bullet_lib::game::inputs;
use bulletformat::ChessBoard;

use bullet_lib::value::loader::ViriBinpackLoader;
use viriformat::dataformat::Filter;

// Attack realted stuff taken from here:
// https://github.com/Yoshie2000/bullet/blob/plenty/examples/plenty/0177r.rs
// slightly modifed to fit the use case

macro_rules! init {
    (|$sq:ident, $size:literal | $($rest:tt)+) => {{
        let mut $sq = 0;
        let mut res = [{$($rest)+}; $size];
        while $sq < $size {
            res[$sq] = {$($rest)+};
            $sq += 1;
        }
        res
    }};
}
pub struct Attacks;
impl Attacks {
    // hyperbola quintessence
    // this gets automatically vectorised when targeting avx or better
    #[inline]
    pub fn bishop(sq: usize, occ: u64) -> u64 {
        let mask = LOOKUP.bishop[sq];

        let mut diag = occ & mask.diag;
        let mut rev1 = diag.swap_bytes();
        diag = diag.wrapping_sub(mask.bit);
        rev1 = rev1.wrapping_sub(mask.swap);
        diag ^= rev1.swap_bytes();
        diag &= mask.diag;

        let mut anti = occ & mask.anti;
        let mut rev2 = anti.swap_bytes();
        anti = anti.wrapping_sub(mask.bit);
        rev2 = rev2.wrapping_sub(mask.swap);
        anti ^= rev2.swap_bytes();
        anti &= mask.anti;

        (diag | anti) & occ
    }

    // shifted lookup
    // files and ranks are mapped to 1st rank and looked up by occupancy
    #[inline]
    pub fn rook(sq: usize, occ: u64) -> u64 {
        let flip = ((occ >> (sq & 7)) & File::A).wrapping_mul(DIAG);
        let file_sq = (flip >> 57) & 0x3F;
        let files = LOOKUP.file[sq][file_sq as usize];

        let rank_sq = (occ >> RANK_SHIFT[sq]) & 0x3F;
        let ranks = LOOKUP.rank[sq][rank_sq as usize];

        (ranks | files) & occ
    }

    #[inline]
    pub fn queen(sq: usize, occ: u64) -> u64 {
        Self::bishop(sq, occ) | Self::rook(sq, occ)
    }


    #[inline]
    pub fn king(sq: usize) -> u64 {
        LOOKUP.king[sq]
    }
}


struct File;
impl File {
    const A: u64 = 0x0101_0101_0101_0101;
    const H: u64 = Self::A << 7;
}

const EAST: [u64; 64] = init!(|sq, 64| (0xFF << (sq & 56)) ^ (1 << sq) ^ WEST[sq]);
const WEST: [u64; 64] = init!(|sq, 64| (0xFF << (sq & 56)) & ((1 << sq) - 1));
const DIAG: u64 = DIAGS[7];
const DIAGS: [u64; 15] = [
    0x0100_0000_0000_0000,
    0x0201_0000_0000_0000,
    0x0402_0100_0000_0000,
    0x0804_0201_0000_0000,
    0x1008_0402_0100_0000,
    0x2010_0804_0201_0000,
    0x4020_1008_0402_0100,
    0x8040_2010_0804_0201,
    0x0080_4020_1008_0402,
    0x0000_8040_2010_0804,
    0x0000_0080_4020_1008,
    0x0000_0000_8040_2010,
    0x0000_0000_0080_4020,
    0x0000_0000_0000_8040,
    0x0000_0000_0000_0080,
];

// masks for hyperbola quintessence bishop attacks
#[derive(Clone, Copy)]
struct Mask {
    bit: u64,
    diag: u64,
    anti: u64,
    swap: u64,
}

struct Lookup {
    queen: [u64; 64],
    king: [u64; 64],
    bishop: [Mask; 64],
    rank: [[u64; 64]; 64],
    file: [[u64; 64]; 64],
}

static LOOKUP: Lookup = Lookup { queen: QUEEN, king: KING, bishop: BISHOP, rank: RANK, file: FILE };

const KING: [u64; 64] = init!(|sq, 64| {
    let mut k = 1 << sq;
    k |= (k << 8) | (k >> 8);
    k |= ((k & !File::A) >> 1) | ((k & !File::H) << 1);
    k ^ (1 << sq)
});

const QUEEN: [u64; 64] = init!(|sq, 64| {
    let rank = sq / 8;
    let file = sq % 8;
    let bishop = DIAGS[file + rank].swap_bytes() ^ DIAGS[7 + file - rank];
    let rook   = (0xFF << (rank * 8)) ^ (0x0101_0101_0101_0101 << file);

    bishop | rook
});

const BISHOP: [Mask; 64] = init!(|sq, 64|
    let bit = 1 << sq;
    let file = sq & 7;
    let rank = sq / 8;
    Mask {
        bit,
        diag: bit ^ DIAGS[7 + file - rank],
        anti: bit ^ DIAGS[    file + rank].swap_bytes(),
        swap: bit.swap_bytes()
    }
);

const RANK_SHIFT: [usize; 64] = init!(|sq, 64| sq - (sq & 7) + 1);

const RANK: [[u64; 64]; 64] = init!(|sq, 64| init!(|occ, 64| {
    let file = sq & 7;
    let mask = (occ << 1) as u64;
    let east = ((EAST[file] & mask) | (1 << 63)).trailing_zeros() as usize;
    let west = ((WEST[file] & mask) | 1).leading_zeros() as usize ^ 63;
    (EAST[file] ^ EAST[east] | WEST[file] ^ WEST[west]) << (sq - file)
}));

const FILE: [[u64; 64]; 64] =
    init!(|sq, 64| init!(|occ, 64| (RANK[7 - sq / 8][occ].wrapping_mul(DIAG) & File::H) >> (7 - (sq & 7))));


// https://chessprogramming.org/Flipping_Mirroring_and_Rotating
fn mirror_horizontal(mut x: u64) -> u64 {
   const K1 : u64 = 0x5555555555555555;
   const K2 : u64 = 0x3333333333333333;
   const K4 : u64 = 0x0f0f0f0f0f0f0f0f;
   x = ((x >> 1) & K1) | ((x & K1) << 1);
   x = ((x >> 2) & K2) | ((x & K2) << 2);
   x = ((x >> 4) & K4) | ((x & K4) << 4);
   return x;
}

#[derive(Clone, Copy, Default)]
pub struct BlockerInputs;
impl inputs::SparseInputType for BlockerInputs {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        768 * 6 * 2  
    }

    fn max_active(&self) -> usize {
        32
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, mut f: F) {
        let occ = mirror_horizontal(pos.occ());

        let mut occ2 = pos.occ();

        let mut diagonal = 0u64;
        let mut straight = 0u64;

        let mut idx = 0;

        while occ2 != 0 {
            let sq = occ2.trailing_zeros();
            let piece = (pos.pcs[idx / 2] >> (4 * (idx & 1))) & 0b0111;

            if piece == 2 || piece == 4 {
                diagonal |= 1u64 << sq;
            }

            if piece == 3 || piece == 4 {
                straight |= 1u64 << sq;
            }

            occ2 &= occ2 - 1;
            idx += 1;
        }

        diagonal = mirror_horizontal(diagonal);
        straight = mirror_horizontal(straight);

        for (piece, square) in pos.into_iter() {
            let c = usize::from(piece & 8 > 0);
            let pc = 64 * usize::from(piece & 7);
            let sq = usize::from(square);

            let stm = [0, 384][c] + pc + (sq ^ 7);
            let ntm = [384, 0][c] + pc + (sq ^ 63);

            let mut attackedR = Attacks::rook(sq ^ 7, occ) & !Attacks::king(sq ^ 7);
            let mut attackedB = Attacks::bishop(sq ^ 7, occ) & !Attacks::king(sq ^ 7);

            if piece != 2 && piece != 4 && piece != 5 {
                attackedB &= diagonal;
            }

            if piece != 3 && piece != 4 && piece != 5 {
                attackedR &= straight;
            }

            let attacked = attackedB | attackedR;

            let mask = LOOKUP.queen[sq ^ 7] & !Attacks::king(sq ^ 7);
            let compact_stm = unsafe { core::arch::x86_64::_pext_u64(attacked, mask) };
            let compact_ntm = unsafe { core::arch::x86_64::_pext_u64(attacked.swap_bytes(), mask.swap_bytes()) };

            debug_assert!(compact_stm.count_ones() <= 19);
            debug_assert!(compact_ntm.count_ones() <= 19);

            f(stm | (compact_stm << 10) as usize, ntm | (compact_ntm << 10) as usize)
        }
    }

    fn shorthand(&self) -> String {
        "(768x768x2)".to_string()
    }

    fn description(&self) -> String {
        "Blocker inputs".to_string()
    }
}

fn main() {
    // hyperparams to fiddle with
    let hl_size = 2 * 64 * 32;
    let initial_lr = 0.001;
    let final_lr = 0.001_f32.powf(5.0);
    let superbatches = 300;
    let wdl_proportion = 0.5;

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(BlockerInputs)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(255),
            SavedFormat::id("l0b").round().quantise::<i16>(255),
            SavedFormat::id("l1w").round().quantise::<i16>(193),
            SavedFormat::id("l1b").round().quantise::<i16>(255 * 127),
            SavedFormat::id("l2w").round().quantise::<i16>(8192),
            SavedFormat::id("l2b").round().quantise::<i16>(8192),
            SavedFormat::id("l3w").round().quantise::<i16>(8192),
            SavedFormat::id("l3b").round().quantise::<i16>(8192),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs| {
            // weights
            let l0 = builder.new_affine("l0", 768 * 6 * 2, hl_size);
            let l1 = builder.new_affine("l1", 2 * hl_size, 8);
            let l2 = builder.new_affine("l2", 8, 32);
            let l3 = builder.new_affine("l3", 32, 1);

            l1.init_with_effective_input_size(6 * hl_size);

            // inference
            // i dont knwo if or why the slice is necessary
            let stm_hidden = l0.forward(stm_inputs).screlu().slice_rows(0, hl_size);
            let ntm_hidden = l0.forward(ntm_inputs).screlu().slice_rows(0, hl_size);
            let hidden_layer = stm_hidden.concat(ntm_hidden);

            let l1_out = l1.forward(hidden_layer).relu();
            let l2_out = l2.forward(l1_out).screlu();

            l3.forward(l2_out)
        });

    let l0_clipping       = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    let stricter_clipping = AdamWParams { max_weight: 0.66, min_weight: -0.66, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l1w", stricter_clipping);
    trainer.optimiser.set_params_for_weight("l1b", stricter_clipping);


    let schedule = TrainingSchedule {
        net_id: "FactorizedThreatAwareOnlyThreatsKingPsqeudoQueenDeeperShakyClip".to_string(),
        eval_scale: 133.0,
        steps: TrainingSteps {
            batch_size: 16384,
            batches_per_superbatch: 6104,
            start_superbatch: 1,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_proportion },
        lr_scheduler: lr::CosineDecayLR { initial_lr, final_lr, final_superbatch: superbatches },
        save_rate: 40,
    };

    let settings = LocalSettings { threads: 4, test_set: None, output_directory: "checkpoints", batch_queue_size: 32 };

    let dataloader = ViriBinpackLoader::new(
        "/data/moly_v2.vf",
        8196,
        8,
        Filter {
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
        }
    );

    trainer.run(&schedule, &settings, &dataloader);

    for fen in [
        "8/8/4kpp1/3p1b2/p6P/2B5/6P1/6K1 b - - 2 47", //https://www.chessgames.com/perl/chessgame?gid=1143956, Bh3!
        "1r4nk/1p1qb2p/3p1r2/p1pPp3/2P1Pp2/5P1P/PP1QNBRK/5R2 b - - 3 30", //https://www.chessgames.com/perl/chessgame?gid=1084375, Qxh3
        "4r3/1k3p1p/2pr4/2Bn4/PP6/3B1pP1/R3p2P/4R1K1 b - - 0 33", //Nf4
        "r4rk1/pp3pbp/1qp3p1/2B5/2BP2b1/Q1n2N2/P4PPP/3RK2R b K - 1 16", //https://www.chessgames.com/perl/chessgame?gid=1008361 Be6
        "2r2rk1/1bpR1p2/1pq1pQp1/p3P2p/P1PR3P/5N2/2P2PPK/8 w - - 2 32", //https://www.chessgames.com/perl/chessgame?gid=1124533 Kg3
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", //startpos
        "r1b1k2r/1p2bpp1/1qn1p3/p1ppPn2/5P1p/1P1P1N1P/PBPQN1P1/1K1R1B1R b kq - 1 13",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R b - - 4 9", //d5
        "8/p4p2/5pkp/1pr5/2P1KP2/6P1/P1R4P/8 b - - 1 32", //Rxc4 0-1
        "1rqb1rk1/3b1ppp/3p4/1p1Np3/p3P3/P1PQ4/1P2BPPP/3R1RK1 w - - 6 22"
    ] {
        let eval = trainer.eval(fen);
        println!("FEN: {fen}");
        println!("EVAL: {}", 133.0 * eval);
    }
}
