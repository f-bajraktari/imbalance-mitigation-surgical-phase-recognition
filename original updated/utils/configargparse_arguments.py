import configargparse


def build_configargparser(parser):
    model_group = parser.add_argument_group(title='Model options')
    dataset_group = parser.add_argument_group(title='Dataset options')
    module_group = parser.add_argument_group(title='Module options')
    trainer_group = parser.add_argument_group(title='Trainer options')

    # gpu args
    # Veraltet seit Lightning v1.7: Passing --gpus; use --devices and --accelerator instead
    # trainer_group.add_argument("--gpus",
    #                            type=int,
    #                            nargs='+',
    #                            default=0,
    #                            help="how many gpus / -1 means all")  # veraltet
    trainer_group.add_argument("--devices",
                               type=int,
                               nargs='+',
                               default=0,
                               help="how many devices to train on / -1 means all")

    # Veraltet seit Lightning v1.5: passing strategies to --accelerator; use --accelerator for hardware and --strategy for plugin
    # trainer_group.add_argument(
    #     "--accelerator",
    #     type=str,
    #     default="ddp",
    #     help="supports four options dp, ddp, ddp_spawn, ddp2",
    # )  # veraltet
    trainer_group.add_argument(
        "--accelerator",
        type=str,
        default="gpu",
        help="accelerator type (cpu, gpu, tpu, auto, etc.)"
    )
    trainer_group.add_argument(
        "--strategy",
        type=str,
        default="ddp",
        help="distributed training strategy (ddp, ddp_spawn, dp, etc.)"
    )

    # Veraltet seit Lightning v1.5: resume_from_checkpoint entfernt; nutzen Sie ckpt_path für Trainer.fit
    # trainer_group.add_argument("--resume_from_checkpoint",
    #                            type=str,
    #                            default=None)  # veraltet
    trainer_group.add_argument("--ckpt_path",
                               type=str,
                               default=None,
                               help="path to checkpoint for resuming (pass to Trainer.fit)")

    trainer_group.add_argument("--log_every_n_steps",
                               type=int,
                               default=50)

    # config module e.g. classification_multiclass
    module_group.add_argument("--module", type=str, required=True)

    # config model e.g. densenet.DenseNet121
    model_group.add_argument("--model", type=str, required=True)

    # config dataset e.g. ham10k.HAM10k
    dataset_group.add_argument("--data_root",
                               default="",
                               required=True,
                               type=str)
    dataset_group.add_argument("--dataset", type=str, required=True)
    dataset_group.add_argument("--out_features", type=int, required=True)
    # Veraltet seit Lightning v1.0: train_percent_check / val_percent_check / test_percent_check entfernt
    # dataset_group.add_argument("--train_percent_check",
    #                            type=float,
    #                            default=1.0)  # veraltet
    # dataset_group.add_argument("--val_percent_check", default=1.0, type=float)  # veraltet
    # dataset_group.add_argument("--test_percent_check", default=1.0, type=float)  # veraltet
    # dataset_group.add_argument("--overfit_pct", default=0.0, type=float)  # veraltet
    dataset_group.add_argument("--limit_train_batches",
                               type=float,
                               default=1.0,
                               help="How much of training dataset to use (float for percent, int for num batches)")
    dataset_group.add_argument("--limit_val_batches",
                               type=float,
                               default=1.0,
                               help="How much of validation dataset to use (float for percent, int for num batches)")
    dataset_group.add_argument("--limit_test_batches",
                               type=float,
                               default=1.0,
                               help="How much of test dataset to use (float for percent, int for num batches)")
    trainer_group.add_argument("--overfit_batches",
                               type=float,
                               default=0.0,
                               help="Overfit percent of training dataset (float) or number of batches (int)")

    # config trainer
    trainer_group.add_argument("--log_interval", type=int, default=100)
    trainer_group.add_argument("--num_workers", type=int, default=8)

    # log root
    trainer_group.add_argument("--num_sanity_val_steps", default=5, type=int)

    # uses this much of dataset

    # max and min epoch
    trainer_group.add_argument("--max_epochs", default=1000, type=int)
    trainer_group.add_argument("--min_epochs", default=1, type=int)

    # check logging frequency
    trainer_group.add_argument("--check_val_every_n_epoch",
                               default=1,
                               type=int)

# Veraltet seit Lightning v1.0: save_top_k und early_stopping_metric entfernt; nutze Callbacks
    # trainer_group.add_argument("--save_top_k", default=1, type=int)  #-1 == all  # veraltet
    # trainer_group.add_argument("--early_stopping_metric", type=str, default="val_loss")  # veraltet

    # neu: Parameter für ModelCheckpoint
    trainer_group.add_argument(
        "--checkpoint_monitor",
        type=str,
        default="val_loss",
        help="Metrik, die für ModelCheckpoint überwacht wird"
    )
    trainer_group.add_argument(
        "--checkpoint_save_top_k",
        type=int,
        default=1,
        help="Anzahl der besten Modelle, die gespeichert werden"
    )
    
    # neu: Parameter für EarlyStopping
    trainer_group.add_argument(
        "--early_stop_monitor",
        type=str,
        default="val_loss",
        help="Metrik, die für EarlyStopping überwacht wird"
    )
    trainer_group.add_argument(
        "--early_stop_patience",
        type=int,
        default=3,
        help="Geduld (in Epochen), bevor EarlyStopping greift"
    )
    # logging
    trainer_group.add_argument("--log_save_interval", default=100, type=int)
    trainer_group.add_argument("--row_log_interval", default=100, type=int)

    # Veraltet: fast_dev_run mit type=str; nutzen Sie action="store_true"
    # trainer_group.add_argument("--fast_dev_run", default=False, type=str)  # veraltet
    trainer_group.add_argument("--fast_dev_run", action="store_true",
                               help="Runs a single batch of train, val, test to detect bugs")

    trainer_group.add_argument("--name", default=None, type=str)
    dataset_group.add_argument("--input_height", default=224, type=int)
    dataset_group.add_argument("--input_width", default=224, type=int)
    trainer_group.add_argument("--on_polyaxon", action="store_true")

    trainer_group.add_argument("--output_path", type=str, default="logs")

    known_args, _ = parser.parse_known_args()
    return parser, known_args
