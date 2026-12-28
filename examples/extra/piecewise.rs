use bullet_lib::{
    game::inputs::Chess768,
    nn::{InitSettings, PiecewiseAffine, Shape, optimiser::AdamW},
    trainer::{
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};

fn main() {
    // hyperparams of the piecewise affine
    // N: number of neurons per square (input size is 64 * N)
    // M: output size
    const N: usize = 16;
    const M: usize = 32;

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
        .save_format(&[])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs| {
            // weights of the piecewise affine: [64 * N, 12 * M]
            // each input neuron has 12 * M weights, one set of M per piece
            let pw = builder.new_weights(
                "pw",
                Shape::new(64 * N, 12 * M),
                InitSettings::Normal { mean: 0.0, stdev: (2.0 / (32.0 * N as f32)).sqrt() },
            );
            let pwb = builder.new_weights("pwb", Shape::new(M, 1), InitSettings::Zeroed);

            // NOTE: the piecewise affine assumes that for every square that has no
            // entry in the indices, the corresponding input block [sq * N, (sq + 1) * N)
            // is zero. The affine below does not actually guarantee this - it only
            // serves to demonstrate the wiring, as blocks of squares without an entry
            // are ignored by the operation regardless of their contents.
            let l0 = builder.new_affine("l0", 768, 64 * N);

            let stm_hidden = builder.apply(PiecewiseAffine {
                weights: pw.annotated_node(),
                biases: Some(pwb.annotated_node()),
                input: l0.forward(stm_inputs).screlu().annotated_node(),
                indices: stm_inputs.annotated_node(),
            });

            let ntm_hidden = builder.apply(PiecewiseAffine {
                weights: pw.annotated_node(),
                biases: Some(pwb.annotated_node()),
                input: l0.forward(ntm_inputs).screlu().annotated_node(),
                indices: ntm_inputs.annotated_node(),
            });

            let l1 = builder.new_affine("l1", 2 * M, 1);
            l1.forward(stm_hidden.concat(ntm_hidden))
        });

    let schedule = TrainingSchedule {
        net_id: "piecewise".to_string(),
        eval_scale: 400.0,
        steps: TrainingSteps { batch_size: 16_384, batches_per_superbatch: 1, start_superbatch: 1, end_superbatch: 10 },
        wdl_scheduler: wdl::ConstantWDL { value: 0.2 },
        lr_scheduler: lr::ConstantLR { value: 0.001 },
        save_rate: 10,
    };

    let settings = LocalSettings { threads: 2, test_set: None, output_directory: "checkpoints", batch_queue_size: 32 };

    let data_loader = DirectSequentialDataLoader::new(&["examples/tests/batch.bf"]);

    trainer.run(&schedule, &settings, &data_loader);

    let eval = 400.0 * trainer.eval("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 0 | 0.0");
    println!("Eval: {eval:.3}cp");
}
