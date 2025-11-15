from tqdm import trange
import torch
import warnings

from torch.utils.data import DataLoader

from logger import Logger
from modules.model import GeneratorFullModel, DiscriminatorFullModel

from torch.optim.lr_scheduler import MultiStepLR

from sync_batchnorm import DataParallelWithCallback

from frames_dataset import DatasetRepeater

warnings.filterwarnings('ignore', message='Detected call of `lr_scheduler.step()` before `optimizer.step()`')

def train(config, generator, discriminator, kp_detector, checkpoint, log_dir, dataset, device_ids):
    train_params = config['train_params']

    optimizer_generator = torch.optim.Adam(generator.parameters(), lr=train_params['lr_generator'], betas=(0.5, 0.999))
    optimizer_discriminator = torch.optim.Adam(discriminator.parameters(), lr=train_params['lr_discriminator'], betas=(0.5, 0.999))
    optimizer_kp_detector = torch.optim.Adam(kp_detector.parameters(), lr=train_params['lr_kp_detector'], betas=(0.5, 0.999))

    if checkpoint is not None:
        start_epoch = Logger.load_cpk(checkpoint, generator, discriminator, kp_detector,
                                      optimizer_generator, optimizer_discriminator,
                                      None if train_params['lr_kp_detector'] == 0 else optimizer_kp_detector)
        scheduler_generator = MultiStepLR(optimizer_generator, train_params['epoch_milestones'], gamma=0.1,
                                          last_epoch=start_epoch - 1)
        scheduler_discriminator = MultiStepLR(optimizer_discriminator, train_params['epoch_milestones'], gamma=0.1,
                                              last_epoch=start_epoch - 1)
        scheduler_kp_detector = MultiStepLR(optimizer_kp_detector, train_params['epoch_milestones'], gamma=0.1,
                                            last_epoch=start_epoch - 1)
    else:
        start_epoch = 0
        scheduler_generator = MultiStepLR(optimizer_generator, train_params['epoch_milestones'], gamma=0.1)
        scheduler_discriminator = MultiStepLR(optimizer_discriminator, train_params['epoch_milestones'], gamma=0.1)
        scheduler_kp_detector = MultiStepLR(optimizer_kp_detector, train_params['epoch_milestones'], gamma=0.1)

    if 'num_repeats' in train_params or train_params['num_repeats'] != 1:
        dataset = DatasetRepeater(dataset, train_params['num_repeats'])
    dataloader = DataLoader(dataset, batch_size=train_params['batch_size'], shuffle=True, num_workers=6, drop_last=True)

    generator_full = GeneratorFullModel(kp_detector, generator, discriminator, train_params)
    discriminator_full = DiscriminatorFullModel(kp_detector, generator, discriminator, train_params)

    if torch.cuda.is_available():
        generator_full = DataParallelWithCallback(generator_full, device_ids=device_ids)
        discriminator_full = DataParallelWithCallback(discriminator_full, device_ids=device_ids)

    with Logger(log_dir=log_dir, visualizer_params=config['visualizer_params'], checkpoint_freq=train_params['checkpoint_freq']) as logger:
        from tqdm import tqdm

        # 使用 'with tqdm(...) as pbar' 来创建进度条对象
        for epoch in tqdm(
            range(start_epoch, train_params['num_epochs']),
            desc="Training",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}"
        ):  # 结束括号，确保语法无误
            with tqdm(
                range(start_epoch, train_params['num_epochs']),
                desc="Training",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}"
            ) as pbar:  # 语法修正：确保正确闭合
                for idx, x in enumerate(dataloader):
                    if idx % 100 == 0:  # 仅每100次打印一次路径
                        print(f"加载的数据索引：{idx}, 当前视频路径：{x['name']}")

                    losses_generator, generated = generator_full(x)

                    loss_values = [val.mean() for val in losses_generator.values()]
                    loss = sum(loss_values)

                    loss.backward()
                    optimizer_generator.step()
                    optimizer_generator.zero_grad()
                    optimizer_kp_detector.step()
                    optimizer_kp_detector.zero_grad()

                    if train_params['loss_weights']['generator_gan'] != 0:
                        optimizer_discriminator.zero_grad()
                        losses_discriminator = discriminator_full(x, generated)
                        loss_values = [val.mean() for val in losses_discriminator.values()]
                        loss = sum(loss_values)

                        loss.backward()
                        optimizer_discriminator.step()
                        optimizer_discriminator.zero_grad()
                    else:
                        losses_discriminator = {}

                    losses_generator.update(losses_discriminator)
                    losses = {key: value.mean().detach().data.cpu().numpy() for key, value in losses_generator.items()}
                    logger.log_iter(losses=losses)

                    # 更新进度条
                    pbar.set_postfix(loss=loss.item())  # 通过 pbar 对象更新损失信息

                scheduler_generator.step()
                scheduler_discriminator.step()
                scheduler_kp_detector.step()

                logger.log_epoch(epoch, {'generator': generator,
                                         'discriminator': discriminator,
                                         'kp_detector': kp_detector,
                                         'optimizer_generator': optimizer_generator,
                                         'optimizer_discriminator': optimizer_discriminator,
                                         'optimizer_kp_detector': optimizer_kp_detector}, inp=x, out=generated)
