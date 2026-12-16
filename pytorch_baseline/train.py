'''
This script handles the training process.
'''

import argparse
from functools import partial
import json
import math
import os
import random
import time

import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from .data_pipeline import ParallelDataset, collate_parallel, load_vocabularies, vocab_fingerprint
from .models.optim import ScheduledOptim
from .models.transformer import Transformer
from .paths import CHECKPOINTS_DIR, LOGS_DIR, PROCESSED_DATA_DIR, repository_path

__author__ = "Yu-Hsiang Huang"

def cal_performance(pred, gold, trg_pad_idx, smoothing=False):
    ''' Apply label smoothing if needed '''

    loss = cal_loss(pred, gold, trg_pad_idx, smoothing=smoothing)

    pred = pred.max(1)[1]
    gold = gold.contiguous().view(-1)
    non_pad_mask = gold.ne(trg_pad_idx)
    n_correct = pred.eq(gold).masked_select(non_pad_mask).sum().item()
    n_word = non_pad_mask.sum().item()

    return loss, n_correct, n_word


def cal_loss(pred, gold, trg_pad_idx, smoothing=False):
    ''' Calculate cross entropy loss, apply label smoothing if needed. '''

    gold = gold.contiguous().view(-1)

    if smoothing:
        eps = 0.1
        n_class = pred.size(1)

        one_hot = torch.zeros_like(pred).scatter(1, gold.view(-1, 1), 1)
        one_hot = one_hot * (1 - eps) + (1 - one_hot) * eps / (n_class - 1)
        log_prb = F.log_softmax(pred, dim=1)

        non_pad_mask = gold.ne(trg_pad_idx)
        loss = -(one_hot * log_prb).sum(dim=1)
        loss = loss.masked_select(non_pad_mask).sum()  # average later
    else:
        loss = F.cross_entropy(pred, gold, ignore_index=trg_pad_idx, reduction='sum')
    return loss


def patch_trg(trg):
    # The collate function already returns [batch, sequence] tensors.
    # Predict the next token from the preceding ground-truth tokens.
    return trg[:, :-1], trg[:, 1:].contiguous().view(-1)


def train_epoch(model, training_data, optimizer, opt, device, smoothing):
    ''' Epoch operation in training phase'''

    model.train()
    total_loss, n_word_total, n_word_correct = 0, 0, 0

    desc = '  - (Training)   '
    for batch in tqdm(training_data, mininterval=2, desc=desc, leave=False):

        # prepare data
        src_seq = batch.src.to(device)
        trg_seq, gold = patch_trg(batch.trg.to(device))

        # forward
        optimizer.zero_grad()
        pred = model(src_seq, trg_seq).flatten(0, 1)

        # backward and update parameters
        loss, n_correct, n_word = cal_performance(
            pred, gold, opt.trg_pad_idx, smoothing=smoothing)
        loss.backward()
        optimizer.step_and_update_lr()

        # note keeping
        n_word_total += n_word
        n_word_correct += n_correct
        total_loss += loss.item()

    loss_per_word = total_loss/n_word_total
    accuracy = n_word_correct/n_word_total
    return loss_per_word, accuracy


def eval_epoch(model, validation_data, device, opt):
    ''' Epoch operation in evaluation phase '''

    model.eval()
    total_loss, n_word_total, n_word_correct = 0, 0, 0

    desc = '  - (Validation) '
    with torch.no_grad():
        for batch in tqdm(validation_data, mininterval=2, desc=desc, leave=False):

            # prepare data
            src_seq = batch.src.to(device)
            trg_seq, gold = patch_trg(batch.trg.to(device))

            # forward
            pred = model(src_seq, trg_seq).flatten(0, 1)
            loss, n_correct, n_word = cal_performance(
                pred, gold, opt.trg_pad_idx, smoothing=False)

            # note keeping
            n_word_total += n_word
            n_word_correct += n_correct
            total_loss += loss.item()

    loss_per_word = total_loss/n_word_total
    accuracy = n_word_correct/n_word_total
    return loss_per_word, accuracy


def train(model, training_data, validation_data, optimizer, device, opt):
    ''' Start training '''

    # Use tensorboard to plot curves, e.g. perplexity, accuracy, learning rate
    if opt.use_tb:
        print("[Info] Use Tensorboard")
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(log_dir=os.path.join(opt.output_dir, 'tensorboard'))

    log_train_file = os.path.join(opt.output_dir, 'train.log')
    log_valid_file = os.path.join(opt.output_dir, 'valid.log')

    print('[Info] Training performance will be written to file: {} and {}'.format(
        log_train_file, log_valid_file))

    with open(log_train_file, 'w') as log_tf, open(log_valid_file, 'w') as log_vf:
        log_tf.write('epoch,loss,ppl,accuracy\n')
        log_vf.write('epoch,loss,ppl,accuracy\n')

    def print_performances(header, ppl, accu, start_time, lr):
        print('  - {header:12} ppl: {ppl: 8.5f}, accuracy: {accu:3.3f} %, lr: {lr:8.5f}, '\
              'elapse: {elapse:3.3f} min'.format(
                  header=f"({header})", ppl=ppl,
                  accu=100*accu, elapse=(time.time()-start_time)/60, lr=lr))

    #valid_accus = []
    valid_losses = []
    for epoch_i in range(opt.epoch):
        print('[ Epoch', epoch_i, ']')

        start = time.time()
        train_loss, train_accu = train_epoch(
            model, training_data, optimizer, opt, device, smoothing=opt.label_smoothing)
        train_ppl = math.exp(min(train_loss, 100))
        # Current learning rate
        lr = optimizer._optimizer.param_groups[0]['lr']
        print_performances('Training', train_ppl, train_accu, start, lr)

        start = time.time()
        valid_loss, valid_accu = eval_epoch(model, validation_data, device, opt)
        valid_ppl = math.exp(min(valid_loss, 100))
        print_performances('Validation', valid_ppl, valid_accu, start, lr)

        valid_losses += [valid_loss]

        checkpoint = {'epoch': epoch_i, 'settings': vars(opt), 'model': model.state_dict()}

        if opt.save_mode == 'all':
            model_name = 'model_accu_{accu:3.3f}.chkpt'.format(accu=100*valid_accu)
            torch.save(checkpoint, os.path.join(opt.checkpoint_dir, model_name))
        elif opt.save_mode == 'best':
            model_name = 'model.chkpt'
            if valid_loss <= min(valid_losses):
                torch.save(checkpoint, os.path.join(opt.checkpoint_dir, model_name))
                print('    - [Info] The checkpoint file has been updated.')

        with open(log_train_file, 'a') as log_tf, open(log_valid_file, 'a') as log_vf:
            log_tf.write('{epoch},{loss: 8.5f},{ppl: 8.5f},{accu:3.3f}\n'.format(
                epoch=epoch_i, loss=train_loss,
                ppl=train_ppl, accu=100*train_accu))
            log_vf.write('{epoch},{loss: 8.5f},{ppl: 8.5f},{accu:3.3f}\n'.format(
                epoch=epoch_i, loss=valid_loss,
                ppl=valid_ppl, accu=100*valid_accu))

        if opt.use_tb:
            tb_writer.add_scalars('ppl', {'train': train_ppl, 'val': valid_ppl}, epoch_i)
            tb_writer.add_scalars('accuracy', {'train': train_accu*100, 'val': valid_accu*100}, epoch_i)
            tb_writer.add_scalar('learning_rate', lr, epoch_i)

def parse_options(argv=None):
    """Read repository-relative configuration; explicit options take precedence."""
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--config', type=repository_path, help='JSON training options.')
    initial, _ = config_parser.parse_known_args(argv)
    parser = argparse.ArgumentParser(
        description='Train Transformer on processed Multi30k Task 1.', parents=[config_parser])
    parser.add_argument('-data_dir', '--data-dir', type=repository_path, default=PROCESSED_DATA_DIR,
                        help='Directory containing vocab.json and the processed splits.')

    parser.add_argument('-epoch', type=int, default=10)
    parser.add_argument('-b', '--batch_size', '--batch-size', type=int, default=64)

    parser.add_argument('-d_model', type=int, default=512)
    parser.add_argument('-d_inner_hid', type=int, default=2048)
    parser.add_argument('-d_k', type=int, default=64)
    parser.add_argument('-d_v', type=int, default=64)

    parser.add_argument('-n_head', type=int, default=8)
    parser.add_argument('-n_layers', type=int, default=6)
    parser.add_argument('-warmup','--n_warmup_steps', type=int, default=4000)
    parser.add_argument('-lr_mul', type=float, default=2.0)
    parser.add_argument('-seed', type=int, default=None)

    parser.add_argument('-dropout', type=float, default=0.1)
    parser.add_argument('-embs_share_weight', action='store_true')
    parser.add_argument('-proj_share_weight', action='store_true')
    parser.add_argument('-scale_emb_or_prj', choices=('emb', 'prj', 'none'), default='prj')

    parser.add_argument('-output_dir', '--output-dir', type=repository_path, default=LOGS_DIR / 'train',
                        help='Directory for training and validation logs.')
    parser.add_argument('-checkpoint_dir', '--checkpoint-dir', type=repository_path,
                        help='Directory for checkpoints (default: under pytorch_baseline/models/checkpoints).')
    parser.add_argument('-use_tb', action='store_true')
    parser.add_argument('-save_mode', type=str, choices=['all', 'best'], default='best')

    parser.add_argument('-no_cuda', '--no-cuda', action='store_true')
    parser.add_argument('-label_smoothing', action='store_true')

    if initial.config is not None:
        try:
            configured = json.loads(initial.config.read_text(encoding='utf-8'))
            if not isinstance(configured, dict):
                raise ValueError('Training configuration must contain a JSON object.')
            actions = {action.dest: action for action in parser._actions
                       if action.dest not in ('help', 'config')}
            unknown = configured.keys() - actions.keys()
            if unknown:
                raise ValueError(f'Unknown training options: {", ".join(sorted(unknown))}.')
            for name, value in configured.items():
                action = actions[name]
                if value is None and action.default is None:
                    continue
                if action.type is int and type(value) is not int:
                    raise ValueError(f'{name} must be an integer.')
                if action.type is float and type(value) not in (int, float):
                    raise ValueError(f'{name} must be a number.')
                if action.type is repository_path:
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f'{name} must be a path string.')
                    configured[name] = repository_path(value)
                if isinstance(action.default, bool) and type(value) is not bool:
                    raise ValueError(f'{name} must be a boolean.')
                if action.choices is not None and value not in action.choices:
                    raise ValueError(f'Invalid {name}: {value!r}.')
            parser.set_defaults(**configured)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    return parser, parser.parse_args(argv)


def main(argv=None):
    parser, opt = parse_options(argv)
    opt.cuda = not opt.no_cuda
    opt.d_word_vec = opt.d_model

    # https://pytorch.org/docs/stable/notes/randomness.html
    # For reproducibility
    if opt.seed is not None:
        torch.manual_seed(opt.seed)
        torch.backends.cudnn.benchmark = False
        # torch.set_deterministic(True)
        np.random.seed(opt.seed)
        random.seed(opt.seed)

    if opt.cuda and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Select a CUDA environment or pass -no_cuda.')
    if min(opt.batch_size, opt.n_warmup_steps, opt.epoch) <= 0:
        parser.error('Batch size, warmup steps and epochs must be positive.')
    if opt.checkpoint_dir is None:
        opt.checkpoint_dir = CHECKPOINTS_DIR / opt.output_dir.name
    if opt.output_dir == opt.checkpoint_dir:
        parser.error('Use separate directories for logs and checkpoints.')
    for directory in (opt.output_dir, opt.checkpoint_dir):
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            parser.error(f'Training output path is already occupied: {directory}')

    device = torch.device('cuda' if opt.cuda else 'cpu')
    try:
        training_data, validation_data = prepare_dataloaders(opt)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    os.makedirs(opt.output_dir, exist_ok=True)
    os.makedirs(opt.checkpoint_dir, exist_ok=True)

    # Keep saved checkpoint settings loadable in weights-only mode.
    for name in ('config', 'data_dir', 'output_dir', 'checkpoint_dir'):
        if getattr(opt, name) is not None:
            setattr(opt, name, str(getattr(opt, name)))

    print(opt)

    transformer = Transformer(
        opt.src_vocab_size,
        opt.trg_vocab_size,
        src_pad_idx=opt.src_pad_idx,
        trg_pad_idx=opt.trg_pad_idx,
        trg_emb_prj_weight_sharing=opt.proj_share_weight,
        emb_src_trg_weight_sharing=opt.embs_share_weight,
        d_k=opt.d_k,
        d_v=opt.d_v,
        d_model=opt.d_model,
        d_word_vec=opt.d_word_vec,
        d_inner=opt.d_inner_hid,
        n_layers=opt.n_layers,
        n_head=opt.n_head,
        dropout=opt.dropout,
        scale_emb_or_prj=opt.scale_emb_or_prj).to(device)

    optimizer = ScheduledOptim(
        optim.Adam(transformer.parameters(), betas=(0.9, 0.98), eps=1e-09),
        opt.lr_mul, opt.d_model, opt.n_warmup_steps)

    train(transformer, training_data, validation_data, optimizer, device, opt)


def prepare_dataloaders(opt):
    src_vocab, trg_vocab = load_vocabularies(opt.data_dir)
    if opt.embs_share_weight and src_vocab.tokens != trg_vocab.tokens:
        raise ValueError('-embs_share_weight requires identical source and target token IDs. '
                         'Preprocess with a shared vocabulary to enable it.')

    opt.src_pad_idx = src_vocab.pad_idx
    opt.trg_pad_idx = trg_vocab.pad_idx
    opt.src_vocab_size = len(src_vocab)
    opt.trg_vocab_size = len(trg_vocab)
    opt.vocab_sha256 = vocab_fingerprint(src_vocab, trg_vocab)

    train_data = ParallelDataset(opt.data_dir, 'train', src_vocab, trg_vocab)
    valid_data = ParallelDataset(opt.data_dir, 'val', src_vocab, trg_vocab)
    collate = partial(collate_parallel, src_pad_idx=opt.src_pad_idx, trg_pad_idx=opt.trg_pad_idx)
    return (
        DataLoader(train_data, batch_size=opt.batch_size, shuffle=True, collate_fn=collate),
        DataLoader(valid_data, batch_size=opt.batch_size, shuffle=False, collate_fn=collate),
    )


if __name__ == '__main__':
    main()
