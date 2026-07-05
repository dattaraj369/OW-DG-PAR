import os
import os
import pprint
from collections import OrderedDict, defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from batch_engine import valid_trainer, batch_trainer
from config import argument_parser
from dataset.AttrDataset import get_multi_dataset
from loss.CE_loss import *
from models.base_block import *
from tools.function import get_pedestrian_metrics
from tools.utils import time_str, save_ckpt, ReDirectSTD, set_seed, select_gpus

from solver import make_optimizer
from solver.scheduler_factory import create_scheduler

set_seed(605)

def main(args):
    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus  # 将--gpus参数映射到环境变量
        print(f"Using GPU(s): {args.gpus}")
    start_time=time_str()
    print(f'start_time is {start_time}')
    log_dir = os.path.join('logs', args.save_place)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
    log_dir = os.path.join(log_dir, start_time)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
    stdout_file = os.path.join(log_dir, f'stdout_{time_str()}.txt')

    if args.redirector:
        print('redirector stdout')
        ReDirectSTD(stdout_file, 'stdout', False)

    pprint.pprint(OrderedDict(args.__dict__))

    print('-' * 60)
    if isinstance(args.dataset, str):
        args.dataset = [args.dataset]
    multi_train_set, multi_valid_set, criterion_dict = get_multi_dataset(args)

    print(dir(multi_train_set))  # 输出所有属性和方法
    train_loader = DataLoader(
        dataset=multi_train_set,
        batch_size=args.batchsize,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    valid_loader = DataLoader(
        dataset=multi_valid_set,
        batch_size=args.batchsize,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = TransformerClassifier(args=args)

    if torch.cuda.is_available():
        model = model.cuda()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params

    print('-' * 60)
    print(f"Total parameters:       {total_params:,}")
    print(f"Trainable parameters:   {trainable_params:,}")
    print(f"Non-trainable params:   {non_trainable_params:,}")
    print(f"Trainable %:            {100 * trainable_params / total_params:.2f}%")
    print('-' * 60)


    trainer(epoch=args.epoch,
            model=model,
            train_loader=train_loader,
            valid_loader=valid_loader,
            criterion_dict=criterion_dict,
            path=log_dir,
            args=args)
    
def trainer(epoch, model, train_loader, valid_loader, criterion_dict, path, args):
    datasets = args.dataset
    for dataset in datasets:
        print(f'================================', dataset, '================================', '\n')
        torch.cuda.empty_cache()
        optimizer = make_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
        scheduler = create_scheduler(optimizer, num_epochs=args.epoch, lr=args.lr, warmup_t=5)
        criterion = criterion_dict[dataset]
        train_loader.dataset.init_set(dataset)
        valid_loader.dataset.init_set(dataset)

        print(f"[DATALOADER] Train dataset size: {len(train_loader.dataset)}")
        print(f"[DATALOADER] Valid dataset size: {len(valid_loader.dataset)}")

        print(f"[DATALOADER] Train steps per epoch: {len(train_loader)}")
        print(f"[DATALOADER] Valid steps per epoch: {len(valid_loader)}")

        if dataset=='DUKE': 
            epoch = args.epoch * 5
        else:
            epoch = args.epoch

        for i in range(1, epoch+1):
            scheduler.step(i)
            train_loss, train_gt, train_probs = batch_trainer(
                epoch=i,
                model=model,
                train_loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                args=args
            )

            valid_loss, valid_gt, valid_probs = valid_trainer(
                model=model,
                valid_loader=valid_loader,
                criterion=criterion,
                args = args
            )
            train_result = get_pedestrian_metrics(train_gt, train_probs)

            print(f'Evaluation on train set, \n',
                  'ma: {:.4f},  pos_recall: {:.4f} , neg_recall: {:.4f} \n'.format(
                      train_result.ma, np.mean(train_result.label_pos_recall), np.mean(train_result.label_neg_recall)),
                  'Acc: {:.4f}, Prec: {:.4f}, Rec: {:.4f}, F1: {:.4f}'.format(
                      train_result.instance_acc, train_result.instance_prec, train_result.instance_recall,
                      train_result.instance_f1))
            
            seen = valid_loader.dataset.current_set.seen_attrs
            unseen = valid_loader.dataset.current_set.unseen_attrs

            valid_result_seen = get_pedestrian_metrics(valid_gt[:, seen], valid_probs[:, seen])
            valid_result_unseen = get_pedestrian_metrics(valid_gt[:, unseen], valid_probs[:, unseen])
            valid_result_all = get_pedestrian_metrics(valid_gt, valid_probs)

            print(f'Evaluation on TEST set (SEEN attrs), \n',
                'ma: {:.4f},  pos_recall: {:.4f} , neg_recall: {:.4f} \n'.format(
                    valid_result_seen.ma,
                    np.mean(valid_result_seen.label_pos_recall),
                    np.mean(valid_result_seen.label_neg_recall)),
                'Acc: {:.4f}, Prec: {:.4f}, Rec: {:.4f}, F1: {:.4f}'.format(
                    valid_result_seen.instance_acc,
                    valid_result_seen.instance_prec,
                    valid_result_seen.instance_recall,
                    valid_result_seen.instance_f1))

            print(f'Evaluation on TEST set (UNSEEN attrs), \n',
                'ma: {:.4f},  pos_recall: {:.4f} , neg_recall: {:.4f} \n'.format(
                    valid_result_unseen.ma,
                    np.mean(valid_result_unseen.label_pos_recall),
                    np.mean(valid_result_unseen.label_neg_recall)),
                'Acc: {:.4f}, Prec: {:.4f}, Rec: {:.4f}, F1: {:.4f}'.format(
                    valid_result_unseen.instance_acc,
                    valid_result_unseen.instance_prec,
                    valid_result_unseen.instance_recall,
                    valid_result_unseen.instance_f1))
            
            print(f'Evaluation on TEST set (ALL attrs), \n',
                'ma: {:.4f},  pos_recall: {:.4f} , neg_recall: {:.4f} \n'.format(
                    valid_result_all.ma,
                    np.mean(valid_result_all.label_pos_recall),
                    np.mean(valid_result_all.label_neg_recall)),
                'Acc: {:.4f}, Prec: {:.4f}, Rec: {:.4f}, F1: {:.4f}'.format(
                    valid_result_all.instance_acc,
                    valid_result_all.instance_prec,
                    valid_result_all.instance_recall,
                    valid_result_all.instance_f1))

            print('-' * 60)

            # ===============================
            # FINAL EPOCH ANALYSIS (UNSEEN ATTRIBUTES)
            # ===============================
            if i == epoch:

                unseen = valid_loader.dataset.current_set.unseen_attrs
                attr_names = valid_loader.dataset.current_set.attributes

                gt_unseen = valid_gt[:, unseen]
                prob_unseen = valid_probs[:, unseen]

                # Predictions
                pred_unseen = (prob_unseen > 0.5).astype(int)

                ma_per_attr = []
                mean_probs = []

                for j in range(gt_unseen.shape[1]):
                    gt_col = gt_unseen[:, j]
                    pred_col = pred_unseen[:, j]

                    pos_idx = (gt_col == 1)
                    neg_idx = (gt_col == 0)

                    pos_acc = (pred_col[pos_idx] == 1).mean() if pos_idx.sum() > 0 else 0
                    neg_acc = (pred_col[neg_idx] == 0).mean() if neg_idx.sum() > 0 else 0

                    ma = (pos_acc + neg_acc) / 2
                    ma_per_attr.append(ma)

                    mean_probs.append(prob_unseen[:, j].mean())

                ma_per_attr = np.array(ma_per_attr)
                mean_probs = np.array(mean_probs)

                # Sort attributes by performance
                sorted_idx = np.argsort(-ma_per_attr)

                print("\n================ UNSEEN ATTRIBUTE ANALYSIS ================")
                print(f"{'Attribute':25s} | {'mA':6s} | {'MeanProb':8s}")
                print("-" * 55)

                for idx in sorted_idx:
                    attr_id = unseen[idx]
                    attr_name = attr_names[attr_id]

                    print(f"{attr_name:25s} | {ma_per_attr[idx]:.4f} | {mean_probs[idx]:.4f}")

                print("==========================================================\n")

            if i % args.epoch_save_ckpt == 0:
                print(f"{path}!")
                save_ckpt(model, os.path.join(path, f'ckpt_{time_str()}_{i}.pth'), i, valid_result_all)

if __name__ == '__main__':
    parser = argument_parser()
    args = parser.parse_args()
    main(args)

    # os.path.abspath()