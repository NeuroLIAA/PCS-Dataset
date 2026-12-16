"""Prepare a local-only cohort archive and audit inherited Eye-Tracking BIDS.

The native EDF/ASC recordings and source trees are never changed. This script
does not present the archived raw sample export as independently validated.
"""
import argparse
from collections import Counter
import csv
import gzip
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

DESCRIPTION = dict(
    Name='Paired-Condition Scene (PCS) Dataset - eye tracking',
    BIDSVersion='1.11.1', DatasetType='raw', License='MIT',
    GeneratedBy=[dict(Name='Pyxations', Version='0.4.0',
                      Description='Staged archival EyeLink sample export; no new event detection.')],
)
ACQUISITION_MESSAGES={
    'beginning_of_target', 'end_of_target', 'beginning_of_stimuli', 'end_of_stimuli',
    'pressed_key_name', 'begin_trial_confidence', 'end_of_trial_confidence',
    'pressed_key_RT', 'VALIDATE', '!CAL', 'RECCFG', 'ELCLCFG', 'GAZE_COORDS',
    'THRESHOLDS', 'ELCL_PROC', 'ELCL_EFIT_PARAMS', '!MODE',
}
NAME=re.compile(r'^(sub-\d+)_ses-([a-zA-Z0-9]+)_task-visualsearch')
FILE=re.compile(r'^sub-\d+_ses-[a-zA-Z0-9]+_task-visualsearch(?:_recording-[a-zA-Z0-9]+_physio(?:events)?\.(?:json|tsv\.gz)|_events\.(?:json|tsv))$')


def csv_rows(path, sep=','):
    with path.open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle,delimiter=sep))


def tsv(rows):
    f=io.StringIO(newline='')
    csv.writer(f,delimiter='\t',lineterminator='\n').writerows(rows)
    return f.getvalue().encode()


def json_data(value):
    return (json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode()


def redact_message(value):
    if value in ('','n/a'):
        return 'n/a'
    kind=re.split(r'[:\s]+',value.strip(),maxsplit=1)[0]
    if kind=='pressed_key_name':
        return value if re.fullmatch(r'pressed_key_name:(?:left|right|None|none|n/a|No response)',value) else kind
    return kind if kind in ACQUISITION_MESSAGES else 'redacted_message'


def redacted_physioevents(path, col):
    with gzip.open(path,'rt',encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.reader(stream,delimiter='\t'))
    for i,row in enumerate(rows):
        # Some existing raw exports end a message with an empty extra field.
        while len(row)>len(col) and not row[-1]: row.pop()
        if len(row)!=len(col):
            raise ValueError(f'Unexpected event row width: {path.name} row {i+1}')
        for name in ('message','pyx_message'):
            if name in col:
                ix=col.index(name); row[ix]=redact_message(row[ix])
    return gzip.compress(tsv(rows),mtime=0)


def recover_markers(path):
    with gzip.open(path,'rt',encoding='utf-8-sig',newline='') as stream:
        rows=csv.reader(stream,delimiter='\t')
        pending=None; pairs=[]
        for row in rows:
            if len(row)<4 or row[2]!='message': continue
            if row[3]=='beginning_of_stimuli':
                if pending is not None: raise ValueError(f'Overlapping search markers: {path.name}')
                pending=float(row[0])
            elif row[3]=='end_of_stimuli':
                if pending is None or float(row[0])<pending: raise ValueError(f'Unmatched search end: {path.name}')
                pairs.append((pending,float(row[0]))); pending=None
    return pairs,pending


def prepare(repo, archive, out):
    raw=archive/'youtube_detection_dataset'; der=archive/'youtube_detection_dataset_derivatives'
    keep_rows=csv_rows(repo/'Papers/shared/data/pcs/cleaning_behavior_release.csv')
    lookup={(r['participant'],r['scene']):r for r in keep_rows}
    keep={'sub-'+r['participant'] for r in keep_rows}
    assert len(lookup)==len(keep_rows)==9176 and len(keep)==83
    # Prepare both raw and derivatives, but make inherited raw QC blocks explicit.
    out.mkdir(parents=True,exist_ok=True)
    with ZipFile(repo/'release_preparation/2026-12-06/zenodo_upload/PCS_code.zip') as code:
        licence=code.read('LICENSE')
    dest=out/'PCS_eye_tracking_QC_CANDIDATE_DO_NOT_UPLOAD.zip'
    counter=Counter(); matched=set(); audit=[]; indexed=[]
    cohort=tsv([['participant_id'],*[[p] for p in sorted(keep)]])
    select_keys={
        'SamplingFrequency','StartTime','Columns','PhysioType','RecordedEye',
        'SampleCoordinateSystem','SampleCoordinateSystemDescription','TaskName',
        'Manufacturer','ScreenWidth','ScreenHeight','Description','OnsetSource',
        'PyxationsCanonicalColumnMap','PyxationsColumnMap','PyxationsTableColumns',
        'PyxationsSampleColumns','PyxationsSampleSchema','PyxationsTimeScale',
        'PyxationsDetectionAlgorithm',
    }
    with ZipFile(dest,'w',compression=ZIP_STORED) as z:
        def save(name, data): z.writestr('eye_tracking/'+name,data,compress_type=ZIP_DEFLATED)
        for sub in sorted(keep):
            for events in sorted((raw/sub).glob('ses-*/beh/*_events.tsv')):
                m=NAME.match(events.name); assert m and m[1]==sub
                session=m[2]; rel=events.parent.relative_to(raw)
                counter['raw_sessions']+=1
                r=csv_rows(events,'\t')
                pairs,dangling=recover_markers(next(events.parent.glob('*eye1_physioevents.tsv.gz')))
                assert len(r)==len(pairs), (sub,session,len(r),len(pairs))
                counter['uncompleted_search_prefixes']+=dangling is not None
                counter['completed_search_markers']+=len(pairs)
                header=[k for k in r[0] if k not in ('source_file',)]
                header+=['search_start_tracker_ms','search_end_tracker_ms','published_analysis']
                body=[]
                ids=set()
                for trial,(start,end) in zip(r,pairs):
                    k=(sub[4:],trial['stimulus']); passed=k in lookup
                    if passed:
                        ref=lookup[k]; assert k not in matched and trial['target_present']==ref['target_present']
                        assert abs((end-start)/1000-float(ref['rt_seconds']))<0.00051,(k,start,end)
                        matched.add(k)
                        indexed.append((sub,session,trial['trial_number'],trial['stimulus'],ref['target_present'],
                                        ref['key_pressed'],ref['correct'],ref['rt_seconds']))
                    ids.add(trial['trial_number'])
                    body.append([trial[k] for k in header[:-3]]+[start,end,int(passed)])
                assert len(ids)==len(r)
                save(events.relative_to(raw).as_posix(),tsv([header,*body]))
                meta=json.loads(events.with_suffix('.json').read_bytes())
                meta.pop('source_file',None)
                meta.update(search_start_tracker_ms={'Description':'EyeLink beginning_of_stimuli message on the unshifted tracker clock.', 'Units':'ms'},
                            search_end_tracker_ms={'Description':'EyeLink end_of_stimuli message on the unshifted tracker clock.', 'Units':'ms'},
                            published_analysis={'Description':'1 if participant and scene entered the 9,176-trial descriptor cohort.'})
                save(events.relative_to(raw).with_suffix('.json').as_posix(),json_data(meta))
                for source,prefix in ((raw,''),(der,'derivatives/Pyxations/')):
                    local=source/rel
                    physio=sorted(local.glob('*_physio.json'))
                    assert len(physio) in ((1,2) if source==raw else (1,))
                    counter['raw_eye_files' if source==raw else 'derivative_recordings']+=len(physio)
                    if source==raw and len(physio)==1: counter['single_eye_exports']+=1
                    for f in physio:
                        assert FILE.fullmatch(f.name)
                        a=json.loads(f.read_bytes()); cols=a['Columns']
                        assert cols[:3]==['timestamp','x_coordinate','y_coordinate']
                        assert a['PhysioType']=='eyetrack' and a['SamplingFrequency']>0
                        data=f.with_suffix('.tsv.gz')
                        with gzip.open(data,'rt',encoding='utf-8-sig') as seq:
                            head=next(seq).rstrip('\r\n').split('\t')
                        assert len(head)==len(cols),(f.name,len(head),len(cols))
                        if source==raw and float(head[0])<=0: counter['raw_nonpositive_initial_timestamp']+=1
                        if source==raw:
                            audit.append(dict(participant_id=sub,session=session,eye=a['RecordedEye'],
                                              first_recorded_value_ms=head[0],first_search_ms=pairs[0][0],
                                              missing_search_end_marker=dangling if dangling is not None else 'n/a'))
                        a={k:v for k,v in a.items() if k in select_keys or k in cols}
                        save(prefix+f.relative_to(source).as_posix(),json_data(a));
                        z.write(data,'eye_tracking/'+prefix+data.relative_to(source).as_posix())
                        ef=f.with_name(f.name.replace('_physio.json','_physioevents.json'))
                        ev=json.loads(ef.read_bytes()); ec=ev['Columns']; assert ev['OnsetSource'] in cols
                        save(prefix+ef.relative_to(source).as_posix(),json_data({k:v for k,v in ev.items() if k in select_keys or k in ec}))
                        save(prefix+ef.relative_to(source).with_suffix('.tsv.gz').as_posix(),redacted_physioevents(ef.with_suffix('.tsv.gz'),ec))
                if counter['raw_sessions']%20==0: print(f"Eye tracking: {counter['raw_sessions']} sessions staged",flush=True)
        assert set(lookup)==matched and counter['raw_sessions']==124
        counter['retained_trials_linked']=len(matched)
        save('participants.tsv',cohort)
        save('dataset_description.json',json_data(DESCRIPTION))
        derivative_root='derivatives/Pyxations/'
        desc=json.loads((der/'dataset_description.json').read_bytes()); desc.pop('SourceDatasets',None)
        save(derivative_root+'dataset_description.json',json_data(desc))
        save(derivative_root+'participants.tsv',cohort)
        save('LICENSE',licence)
        save('derivatives/pcs_analysis/dataset_description.json',json_data(dict(
            Name='PCS descriptor analysis roster', BIDSVersion='1.11.1',
            DatasetType='derivative', GeneratedBy=[dict(Name='pcs_analysis')], License='MIT')))
        save('derivatives/pcs_analysis/pcs_analysis_trials.tsv',tsv([
            ['participant_id','session','bids_trial_number','scene','target_present','response_key','correct','response_time_s'],
            *sorted(indexed)]))
        save('derivatives/pcs_analysis/README.md','''# PCS analysis trial index

The table identifies the exact 9,176 trials in the current manuscript.
`bids_trial_number` joins to `trial_number` within participant and session;
`scene` independently cross-checks `stimulus`. `response_key`: 0 = absent
(left arrow), 1 = present (right arrow). RT is in seconds and derived from
the difference between the two EyeLink search messages. `pcs_analysis_trials.tsv`
is a project-specific supplementary table; do not interpret it as a native BIDS suffix.
'''.encode())
        save('derivatives/pcs_analysis/.bidsignore',b'pcs_analysis_trials.tsv\n')
        save('README.md','''# LOCAL QC CANDIDATE — DO NOT DEPOSIT

Release roster: 83 participants and all 124 of their recorded sessions.
Only 122 sessions contributed trials to the 9,176-trial descriptor analysis.
The archived raw exports were preserved byte-for-byte for the continuous signals;
the input recordings are not changed. Ten historical sessions have only one
exported eye. Check these against native EyeLink data. The archived raw export
also has suspicious numeric rows at the start of many continuous files. The
first genuine sample and timing origin require independent EDF/ASC verification
and re-export if required. Do not set artificial zeros or interpolate gaps.

The task tables preserve their legacy `onset`/`duration` column and also record
recovered search marker times on the unshifted tracker clock; these are not an
assertion of BIDS timing alignment. The two abandoned trailing search starts
were not given invented end times. No EDF, legacy raw CSV, old participant
codes, source behavioural filenames, native headers or nested Pyxations provenance
are included. Device messages are limited to recognised categories or redacted;
numeric continuous arrays are preserved. The final privacy and local BIDS
validator checks are pending; do not upload this candidate.
'''.encode())
    with ZipFile(dest) as z:
        names=z.namelist(); assert len(set(names))==len(names)
        assert not any(Path(k).suffix.lower() in ('.edf','.asc','.log') for k in names)
        assert len({k.split('/')[1] for k in names if k.startswith('eye_tracking/sub-')})==83
        assert z.testzip() is None
    (out/'eye_tracking_QC_report.json').write_bytes(json_data(dict(
        checks=dict(counter), raw_format_clearance='blocked pending independent EDF/ASC check',
        validator='not run; use local BIDS validator after raw timing audit',
        derivative_clearance='candidate: privacy and official validator still pending',
        raw_sessions_in_analysed_trial_index=len({x[:2] for x in indexed}),
        historical_one_button_participant_not_in_archive=True)))
    with (out/'raw_session_checks_LOCAL_ONLY.tsv').open('wb') as f:
        f.write(tsv([list(audit[0]),*[list(x.values()) for x in audit]]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('repo','archive','out'): p.add_argument(arg,type=Path)
    a=p.parse_args(); prepare(a.repo,a.archive,a.out)
