"""Read and validate S11 sampling, without training or reporting untrained MPJPE."""
from common import write_json
from exps.fd_simlpe_h36m.config import resolve_path
import collections
import torch
from lib.datasets.fd_h36m import FDH36M, ACTIONS


def main():
    torch.set_num_threads(2)
    dataset = FDH36M(resolve_path('data'),'validation',50,25)
    counts = collections.Counter(action for _,_,action in dataset.samples)
    assert all(counts[i] == 256 for i in range(15))
    x,y,_ = dataset[0]
    assert x.shape == (50,32,3) and y.shape == (25,32,3)
    assert all(torch.isfinite(seq).all() for seq in dataset.sequences)
    result = dict(split='validation',subject='S11',total_windows=len(dataset),
                  samples_per_action={a:counts[i] for i,a in enumerate(ACTIONS)},
                  stored_sequences=len(dataset.sequences),history_shape=list(x.shape),future_shape=list(y.shape),
                  units='meters',fps=25,status='DATA_CHECK_ONLY_NO_MODEL_EVALUATION')
    output = resolve_path('runs/fd_checks/data_check.json')
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,result)
    print(result,flush=True)


if __name__ == '__main__':
    main()
