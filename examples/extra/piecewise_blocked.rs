use bullet_lib::{
    game::inputs::Chess768,
    nn::optimiser::AdamW,
    trainer::{
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};

fn main() {
    // hyperparams of the blocked piecewise affine
    // N: number of neurons per square (input size is 64 * N)
    // M: output size per square (output size is 64 * M)
    const N: usize = 32;
    const M: usize = 32;

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
        .save_format(&[])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs| {
            // NOTE: the blocked piecewise affine assumes that for every square that has no
            // entry in the indices, the corresponding input block [sq * N, (sq + 1) * N)
            // is zero. The affine below does not actually guarantee this - it only serves
            // to demonstrate the wiring, as blocks of squares without an entry produce a
            // zero output block regardless of their contents.
            let l0 = builder.new_affine("l0", 768 * 12, 64 * N);

            let pwb = builder.new_piecewise_affine_blocked("pwb", 64 * N, M);

            let stm_hidden = pwb.forward(l0.forward(stm_inputs).screlu(), stm_inputs);
            let ntm_hidden = pwb.forward(l0.forward(ntm_inputs).screlu(), ntm_inputs);

            let l1 = builder.new_affine("l1", 2 * 64 * M, 1);
            l1.forward(stm_hidden.concat(ntm_hidden))
        });

    let schedule = TrainingSchedule {
        net_id: "piecewise_blocked".to_string(),
        eval_scale: 400.0,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: 128,
            start_superbatch: 1,
            end_superbatch: 10,
        },
        wdl_scheduler: wdl::ConstantWDL { value: 0.2 },
        lr_scheduler: lr::ConstantLR { value: 0.001 },
        save_rate: 10,
    };

    let settings = LocalSettings { threads: 2, test_set: None, output_directory: "checkpoints", batch_queue_size: 32 };

    let data_loader = DirectSequentialDataLoader::new(&["data/1-akimbo-SHA-E95D929.bin"]);

    trainer.run(&schedule, &settings, &data_loader);

    let eval = 400.0 * trainer.eval("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 0 | 0.0");
    println!("Eval: {eval:.3}cp");
}
