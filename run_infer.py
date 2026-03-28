


import torch
import logging
import os
import copy
from misc.utils import log_info
from docopt import docopt

# -------------------------------------------------------------------------------------------------------

if __name__ == '__main__':
    sub_cli_dict = {'tile': tile_cli}
    args = docopt(__doc__, help=False, options_first=True,
                  version='v1.0')
    sub_cmd = args.pop('<command>')
    sub_cmd_args = args.pop('<args>')

    # ! TODO: where to save logging
    logging.basicConfig(
        level=logging.INFO,
        format='|%(asctime)s.%(msecs)03d| [%(levelname)s] %(message)s', datefmt='%Y-%m-%d|%H:%M:%S',
        handlers=[
            logging.FileHandler("debug.log"),
            logging.StreamHandler()
        ]
    )

    if args['--help'] and sub_cmd is not None:
        if sub_cmd in sub_cli_dict:
            print(sub_cli_dict[sub_cmd])
        else:
            print(__doc__)
        exit()
    if args['--help'] or sub_cmd is None:
        print(__doc__)
        exit()

    sub_args = docopt(sub_cli_dict[sub_cmd], argv=sub_cmd_args, help=True)

    args.pop('--version')
    gpu_list = args.pop('--gpu')
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_list

    nr_gpus = torch.cuda.device_count()
    log_info('Detect #GPUS: %d' % nr_gpus)

    args = {k.replace('--', ''): v for k, v in args.items()}
    sub_args = {k.replace('--', ''): v for k, v in sub_args.items()}
    if args['model_path'] == None:
        raise Exception('A model path must be supplied as an argument with --model_path.')

    nr_types = int(args['nr_types']) if int(args['nr_types']) > 0 else None
    method_args = {
        'method': {
            'model_args': {
                'nr_types': nr_types,
                'mode': args['model_mode'],
            },
            'model_path': args['model_path'],
        },
        'type_info_path': None if args['type_info_path'] == '' \
            else args['type_info_path'],
    }

    # ***
    run_args = {
        'batch_size': int(args['batch_size']) * nr_gpus,

        'nr_inference_workers': int(args['nr_inference_workers']),
        'nr_post_proc_workers': int(args['nr_post_proc_workers']),
    }

    if args['model_mode'] == 'fast':
        run_args['patch_input_shape'] = 1200
        run_args['patch_output_shape'] = 1200
    else:
        run_args['patch_input_shape'] = 270
        run_args['patch_output_shape'] = 80

    if sub_cmd == 'tile':
        run_args.update({
            'input_dir': sub_args['input_dir'],
            'output_dir': sub_args['output_dir'],

            'mem_usage': float(sub_args['mem_usage']),
            'draw_dot': sub_args['draw_dot'],
            'save_qupath': sub_args['save_qupath'],
            'save_raw_map': sub_args['save_raw_map'],
        })

    # ***


    from infer.tile import InferManager

    infer = InferManager(**method_args)
    infer.process_file_list(run_args)

    
