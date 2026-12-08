import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--local_rank", type=int, default=-1)
parser.add_argument('--epoch',       type=int,   default=100,   help='epoch number')
parser.add_argument('--lr',          type=float, default=1e-5,  help='learning rate')
parser.add_argument('--batchsize',   type=int,   default=2,    help='training batch size')
parser.add_argument('--trainsize',   type=int,   default=384,   help='training dataset size')
parser.add_argument('--clip',        type=float, default=0.5,   help='gradient clipping margin')
parser.add_argument('--lw',          type=float, default=0.001, help='weight')
parser.add_argument('--decay_rate',  type=float, default=0.1,   help='decay rate of learning rate')
parser.add_argument('--decay_epoch', type=int,   default=40,    help='every n epochs decay learning rate')

#pretrained backbone parameters path
parser.add_argument('--load',        type=str,   default='/home/zqq/桌面/ly/S2A/Pretrained/swin_base_patch4_window12_384_22k.pth',  help='train from checkpoints')
parser.add_argument('--gpu_id',      type=str,   default='1',   help='train use gpu')




#dataset path of different task.
parser.add_argument('--rgb_label_root',      type=str, default='/home/zqq/桌面/ly/UVT20K/Train/RGB/',           help='the training rgb images root')
parser.add_argument('--depth_label_root',    type=str, default='/home/zqq/桌面/ly/UVT20K/Train/T/',         help='the training depth images root')
parser.add_argument('--gt_label_root',       type=str, default='/home/zqq/桌面/ly/UVT20K/Train/GT/',            help='the training gt images root')


parser.add_argument('--val_rgb_root',        type=str, default='/home/zqq/桌面/ly/VT5000-Test_unalign/RGB/',      help='the test rgb images root')
parser.add_argument('--val_depth_root',      type=str, default='/home/zqq/桌面/ly/VT5000-Test_unalign/T/',    help='the test depth images root')
parser.add_argument('--val_gt_root',         type=str, default='/home/zqq/桌面/ly/VT5000-Test_unalign/GT/',       help='the test gt images root')


parser.add_argument('--save_path',           type=str, default='/home/zqq/桌面/ly/S2A/checkpoints1/',    help='the path to save models and logs')


opt = parser.parse_args()























