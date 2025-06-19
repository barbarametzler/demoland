import os
import timm
import torch

import terratorch
import terratorch # even though we don't use the import directly, we need it so that the models are available in the timm registry
from terratorch.models import PrithviModelFactory

from terratorch.datamodules import GenericNonGeoSegmentationDataModule

from terratorch.models.model import AuxiliaryHead
from terratorch.tasks import SemanticSegmentationTask


from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint, RichProgressBar
from lightning.pytorch.loggers import TensorBoardLogger

# find available prithvi models by name
print(timm.list_models("prithvi*"))
# and those with pretrained weights
print(timm.list_pretrained("prithvi*"))

# instantiate your desired model with features_only=True to obtain a backbone
model = timm.create_model(
    "prithvi_vit_100", num_frames=1, pretrained=True, features_only=True
)

model_factory = PrithviModelFactory()

# Let's build a segmentation model
# Parameters prefixed with backbone_ get passed to the backbone
# Parameters prefixed with decoder_ get passed to the decoder
# Parameters prefixed with head_ get passed to the head

model = model_factory.build_model(task="segmentation",
        backbone="prithvi_vit_100",
        decoder="FCNDecoder",
        in_channels=3,
        bands=[0,1,2],
        num_classes=14,
        pretrained=True,
        num_frames=1,
        decoder_channels=128,
        head_dropout=0.2
    )

batch_size = 
num_workers = 0
train_val_test = [
    "/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/images/england/224_train_images",
    "/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/images/england/224_val_images",
    "/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/images/england/224_val_images",
]

train_val_test_labels = {
    "train_label_data_root": "/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/images/england/224_train_labels",
    "val_label_data_root": "/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/images/england/224_val_labels",
    "test_label_data_root": "/bask/homes/f/fedu7800/vjgo8416-demoland/satellite_demoland/data/images/england/224_val_labels",
}


# from https://github.com/NASA-IMPACT/hls-foundation-os/blob/main/configs/burn_scars.py
means=[416.08615826778623,
       655.4701076503729,
       909.2408817770761
    ]
stds=[
    147.32469053540373,
    126.92807312736596,
    91.82992996339435
    ]
datamodule = GenericNonGeoSegmentationDataModule(
    batch_size,
    num_workers,
    *train_val_test,
    "*.tif", # img grep
    "*.tif", # label grep
    means,
    stds,
    14, # num classes
    **train_val_test_labels,

    # if transforms are defined with Albumentations, you can pass them here
    # train_transform=train_transform,
    # val_transform=val_transform,
    # test_transform=test_transform,

    # edit the below for your usecase
    dataset_bands=[
    0,1,2
    ],
    output_bands=[
    0,1,2
    ],
    no_data_replace=14,
    no_label_replace=14,
)
# we want to access some properties of the train dataset later on, so lets call setup here
# if not, we would not need to
datamodule.setup("fit")

epochs = 10 # 1 epoch for demo
lr = 1e-3
model_args = {
        "backbone":"prithvi_vit_100",
        "decoder":"FCNDecoder",
        "in_channels": 3,
        "num_classes": 14,
        "bands": [0,1,2
        ],
        "pretrained": True,
        "num_frames":1,
        "decoder_channels":128,
        "head_dropout":0.2
}

task = SemanticSegmentationTask(
    model_args,
    "PrithviModelFactory",
    loss="ce",
    aux_loss={"fcn_aux_head": 0.4},
    lr=lr,
    ignore_index=999,
    optimizer="AdamW",
    optimizer_hparams={"weight_decay": 0.05},
    aux_heads=[
        AuxiliaryHead( # define an auxiliary head
            "fcn_aux_head",
            "FCNDecoder",
            {"decoder_channels": 128, "decoder_in_index": 2, "decoder_num_convs": 2, "head_channel_list": [64]},
        )
    ],
)


accelerator = "gpu"
experiment = "tutorial"
if not os.path.isdir("tutorial_experiments"):
    os.mkdir("tutorial_experiments")
default_root_dir = os.path.join("tutorial_experiments", experiment)
checkpoint_callback = ModelCheckpoint(monitor=task.monitor, save_top_k=1, save_last=True)
early_stopping_callback = EarlyStopping(monitor=task.monitor, min_delta=0.00, patience=20)
logger = TensorBoardLogger(save_dir=default_root_dir, name=experiment)

trainer = Trainer(
    # precision="16-mixed",
    accelerator=accelerator,
    callbacks=[
        RichProgressBar(),
        checkpoint_callback,
        LearningRateMonitor(logging_interval="epoch"),
    ],
    logger=logger,
    max_epochs=epochs, # train only one epoch for demo
    default_root_dir=default_root_dir,
    log_every_n_steps=100,
    check_val_every_n_epoch=1

)
trainer.fit(model=task, datamodule=datamodule)

trainer.test(model=task, datamodule=datamodule)