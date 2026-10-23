"""Compute aggregate alpha from separately authorized, private scored-item CSV files."""
import argparse
import json
from pathlib import Path

import pandas as pd

from run_analysis import REPO, external_directory
from tez_ml.reliability import cronbach_alpha


def run(input_dir, output_dir):
    input_dir,output_dir=external_directory(input_dir),external_directory(output_dir)
    if not input_dir.is_dir():
        raise ValueError('Private input directory does not exist.')
    if output_dir==input_dir or input_dir in output_dir.parents or output_dir in input_dir.parents:
        raise ValueError('Private input and output directories must not overlap.')
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError('Use a new or empty output directory.')
    keys=json.loads((REPO/'docs/reliability_item_keys.json').read_text())
    counts={'vanderbilt':28,'bcdo':12,'perfectionism':18,'student_adhd':24,'anxiety':38}
    inputs={}
    for file_key,n_items in counts.items():
        path=(input_dir/f'{file_key}_items.csv').resolve()
        external_directory(path)
        frame=pd.read_csv(path,float_precision='round_trip')
        if list(frame.columns)!=[f'Soru{i}' for i in range(1,n_items+1)]:
            raise ValueError('Scored item columns must be Soru1,...,SoruN, without identifier fields.')
        inputs[file_key]=frame
    if len({len(frame) for frame in inputs.values()})!=1:
        raise ValueError('All five item files must contain the same analytical sample.')
    results=[]
    for key in keys:
        values=inputs[key['file_key']][[f'Soru{i}' for i in key['items']]]
        results.append(dict(scale=key['scale'],n=len(values),items=values.shape[1],
                            alpha_raw=cronbach_alpha(values)))
    output_dir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(output_dir/'cronbach_alpha.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',required=True)
    parser.add_argument('--output-dir',required=True)
    args=parser.parse_args()
    run(args.input_dir,args.output_dir)
    print('Completed. Only aggregate alpha values written outside the repository.')
