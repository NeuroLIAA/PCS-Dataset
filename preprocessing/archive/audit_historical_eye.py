"""Read-only reproduction of historical best-eye choices; no gaze reprocessing."""
from pathlib import Path
import argparse,ast,hashlib,json,subprocess,zipfile
import pandas as pd
def main():
    p=argparse.ArgumentParser();p.add_argument('--pyxations-root',type=Path,required=True);p.add_argument('--source-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    source=subprocess.check_output(['git','-C',str(a.pyxations_root),'show','v0.2.10:pyxations/bids_formatting.py'],text=True,encoding='utf-8')
    newer=subprocess.check_output(['git','-C',str(a.pyxations_root),'show','v0.3.0:pyxations/bids_formatting.py'],text=True,encoding='utf-8')
    def find(source):return next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=='find_besteye')
    node=find(source);assert ast.dump(node)==ast.dump(find(newer))
    # Compile just this pure DataFrame function, not the historical package,
    # parser, event detector or process-pool entry points.
    function_source=ast.get_source_segment(source,node);namespace={}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'historical_find_besteye','exec'),namespace)
    choose=namespace['find_besteye'];checks=[];sources=[]
    for path in sorted((a.source_root/'youtube_detection_dataset_derivatives').glob('sub-*/ses-*/beh/*eyelink_physioevents.tsv.gz')):
        sidepath=path.with_name(path.name.replace('_physioevents.tsv.gz','_physio.json'))
        side=json.loads(sidepath.read_text());df=pd.DataFrame(side['PyxationsCalibration']['Records'])
        df=df[['line','Line_number','Calib_index']]
        choices={int(i):choose(g) for i,g in df.groupby('Calib_index',sort=True)}
        indexes=list(df.Calib_index.unique());propagated={};previous=None
        if choices[int(indexes[0])]!='M':
            for index in indexes:
                value=choices[int(index)]
                if value=='M':value=previous
                propagated[int(index)]=value;previous=value
        meta=json.loads(path.with_name(path.name.removesuffix('.tsv.gz')+'.json').read_text())
        ev=pd.read_csv(path,sep='\t',header=None,names=meta['Columns'],usecols=['pyxations_table','pyx_eye','pyx_calib_index','pyx_trial_number'],na_values=['n/a'])
        ev=ev[ev.pyxations_table.isin(['fix','sacc'])&ev.pyx_trial_number.ge(0)]
        for index,g in ev.groupby('pyx_calib_index'):
            saved=sorted(g.pyx_eye.dropna().astype(str).unique());expected=propagated.get(int(index))
            checks.append({'session':str(path.parents[1].relative_to(a.source_root)),'calibration':int(index),'saved_eye':'/'.join(saved),
                'historical_raw_choice':choices.get(int(index)),'historical_applied_choice':expected,
                'matches_historical':bool(len(saved)==1 and saved[0]==expected),'events':len(g)})
        sources.append({'path':str(sidepath),'sha256':hashlib.sha256(sidepath.read_bytes()).hexdigest()})
    result=pd.DataFrame(checks);result.to_csv(a.output_dir/'historical_eye_choices.csv',index=False)
    report={'sessions':len(sources),'groups':len(result),'matches':int(result.matches_historical.sum()),
        'mismatches':result[~result.matches_historical].to_dict('records'),
        'historical_function_identical_in':['v0.2.10','v0.3.0'],
        'historical_function_sha256':hashlib.sha256(function_source.encode()).hexdigest(),
        'method':'Original function applied to saved calibration rows with original row order/index; missing-validation M inherits previous valid eye exactly as the historical parser. No event detection or eye reselection.',
        'original_installed_commit_identified':False,'canonical_or_manuscript_changes':False,'inputs':sources}
    (a.output_dir/'historical_eye_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='inputs'},indent=2))
if __name__=='__main__':main()
