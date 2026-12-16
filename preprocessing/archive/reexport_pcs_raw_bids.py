"""Regenerate only the raw part of the PCS candidate from native EyeLink EDFs."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zipfile import ZIP_STORED, ZipFile

import polars as pl

from pyxations import bids
import prepare_zenodo_eye_candidate
from prepare_zenodo_eye_candidate import csv_rows, json_data, redact_message, tsv


ZIP_NAME = 'PCS_eye_tracking_REEXPORTED_PENDING_BIDS_VALIDATION.zip'
SAMPLE_CLOCK_COLUMNS = ['timestamp','x_coordinate','y_coordinate','pupil_size']


def hash_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save_json(path, value):
    temp=path.with_suffix('.tmp'); temp.write_bytes(json_data(value)); temp.replace(path)


def tsv_bytes(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig')),delimiter='\t'))


def search_events(original, events):
    """Pair completed eye-tracker searches; require exact agreement with the prior audit."""
    pending=None; pairs=[]
    chosen=events.filter(pl.col('message').is_in(['beginning_of_stimuli','end_of_stimuli']))
    for time,message in chosen.select('onset','message').iter_rows():
        if message=='beginning_of_stimuli':
            if pending is not None: raise ValueError('Overlapping search starts in EDF')
            pending=time
        else:
            if pending is None or time<pending: raise ValueError('Unmatched search end in EDF')
            pairs.append((pending,time)); pending=None
    expected=[(float(r['search_start_tracker_ms']),float(r['search_end_tracker_ms'])) for r in original]
    if pairs!=expected: raise ValueError('Native EDF search markers differ from the prior audited timing table')
    return pairs,pending is not None


def fast_tsv(path, frame):
    memory=io.BytesIO()
    frame.write_csv(memory,separator='\t',include_header=False,null_value='n/a')
    path.write_bytes(gzip.compress(memory.getvalue(),compresslevel=2,mtime=0))


def eyes_from_record_modes(messages):
    modes={value.split()[-1] for value in messages if value and value.startswith('!MODE RECORD ')}
    if not modes or not modes<={'L','R','LR','RL'}:
        raise ValueError(f'Unexpected EyeLink recording modes: {modes}')
    return {eye for letter,eye in {'L':'left','R':'right'}.items() if any(letter in m for m in modes)}


def convert_session(z, member, legacy, home, edfs, native_hashes, converter, stage):
    rel=member.removeprefix('eye_tracking/')
    old_raw=legacy/rel
    old=csv_rows(old_raw,'\t')
    names={Path(r['source_file']).stem.casefold() for r in old}
    if len(names)!=1: raise ValueError('Expected one native session per task table')
    edf=edfs[next(iter(names))]
    if hash_file(edf)!=native_hashes[edf.name.casefold()]:
        raise ValueError('Source EDF hash does not match the original archive manifest')
    source_table=tsv_bytes(z.read(member))
    relpath=Path(rel)
    out=home/relpath.parent
    out.mkdir(parents=True,exist_ok=True)
    done=out/'_verified.json'
    if done.exists(): return json.loads(done.read_bytes())

    with tempfile.TemporaryDirectory(prefix='one-edf-',dir=stage) as directory:
        asc=Path(directory)/'source.asc'
        result=subprocess.run([str(converter),'-failsafe',str(edf),str(asc)],
                              capture_output=True,text=True,errors='replace',check=False)
        if not asc.is_file() or not asc.stat().st_size:
            raise ValueError(f'EDF2ASC did not create a recording (exit {result.returncode})')
        b=bids._read_eyelink_bundle(asc)
    pairs,incomplete=search_events(source_table,b.events)
    eyes=[e.recorded_eye for e in b.recordings]
    old_sidecars={json.loads(f.read_bytes())['RecordedEye']:f.name for f in old_raw.parent.glob('*_physio.json')}
    archived_evt=next(old_raw.parent.glob('*eye1_physioevents.tsv.gz'))
    with gzip.open(archived_evt,'rt',encoding='utf-8-sig',newline='') as stream:
        archived_modes=eyes_from_record_modes(row[3] for row in csv.reader(stream,delimiter='\t')
                                             if len(row)>3 and row[2]=='message')
    native_modes=eyes_from_record_modes(b.events['message'])
    if set(eyes)!=native_modes or native_modes!=archived_modes:
        raise ValueError(f'Raw eyes {eyes}, native recording modes {native_modes}, archived recording modes {archived_modes}')
    if set(old_sidecars)!=archived_modes and not (archived_modes=={'right'} and set(old_sidecars)=={'left','right'}):
        raise ValueError('Unexpected eye-count change; not one of the known phantom left-eye exports')
    starts={e.recorded_eye:e.samples.item(0,'timestamp') for e in b.recordings}
    anchor=min(starts.values())
    # Verify the number of unique timestamps against the native converter when
    # it emits a summary. A discrepancy is recorded rather than silently ignored.
    count=re.search(r'([\d,]+) samples,\s+[\d,]+ blocks',result.stdout+'\n'+result.stderr)
    n_vendor=int(count[1].replace(',','')) if count else None
    n_timestamps=pl.concat([e.samples['timestamp'] for e in b.recordings]).n_unique()
    predecessor_meta=json.loads(z.read(member.removesuffix('.tsv')+'.json'))
    predecessor_meta['onset']={'Description':'Search-scene onset from the EyeLink message, relative to the first raw sample of either eye.', 'Units':'s'}
    predecessor_meta['duration']={'Description':'Time from the EyeLink search-scene onset to search end.', 'Units':'s'}
    fields=list(source_table[0]); rows=[]
    for row,(start,end) in zip(source_table,pairs):
        row['onset']=f'{(start-anchor)/1000:.3f}'
        row['duration']=f'{(end-start)/1000:.3f}'
        rows.append([row[k] for k in fields])
    rows.sort(key=lambda r: float(r[0]))
    (home/rel).write_bytes(tsv([fields,*rows]))
    (home/relpath.with_suffix('.json')).write_bytes(json_data(predecessor_meta))
    root=relpath.name.removesuffix('_events.tsv')
    for i,e in enumerate(b.recordings,1):
        prefix=root+f'_recording-eye{i}'
        old_meta=json.loads(z.read('eye_tracking/'+(relpath.parent/old_sidecars[e.recorded_eye]).as_posix()))
        assert old_meta['RecordedEye']==e.recorded_eye
        samples=e.samples.select(SAMPLE_CLOCK_COLUMNS)
        first=samples.item(0,'timestamp'); last=samples.item(-1,'timestamp')
        assert last>=first and samples['timestamp'].is_sorted()
        old_meta.update(Columns=SAMPLE_CLOCK_COLUMNS, StartTime=(starts[e.recorded_eye]-anchor)/1000,
                        SamplingFrequency=e.sampling_frequency)
        old_meta.pop('calibration_index',None); old_meta.pop('line_number',None)
        old_meta['Description']='Regenerated from native EDF with EyeLink recording boundaries; tracker timestamps in milliseconds are kept. No gap interpolation.'
        fast_tsv(out/(prefix+'_physio.tsv.gz'),samples)
        (out/(prefix+'_physio.json')).write_bytes(json_data(old_meta))
        dev=bids._events_for_recording(b.events,recorded_eye=e.recorded_eye,available_eyes=eyes)
        dev=dev.drop('line_number')  # don't expose source-file indexing information
        dev=dev.with_columns(pl.col('message').map_elements(redact_message,return_dtype=pl.String))
        bids._write_physio_events(dev,destination=out,prefix=prefix)
    info=dict(raw_directory=relpath.parent.as_posix(),eyes=eyes,first_sample_tracker_ms=anchor,
              samples_per_eye={e.recorded_eye:e.samples.height for e in b.recordings},
              native_converter_samples=n_vendor,distinct_sample_times=n_timestamps,
              completed_trials=len(pairs),retained_trials=sum(int(r['published_analysis']) for r in source_table),
              abandoned_trailing_start=incomplete,removed_phantom_left_eye=set(old_sidecars)!=set(eyes))
    save_json(done,info)
    return info


def pack(previous, raw, out, inf):
    partial=out/(ZIP_NAME+'.partial')
    raw_files={f'eye_tracking/{f.relative_to(raw).as_posix()}':f for f in raw.rglob('*')
               if f.is_file() and f.name!='_verified.json'}
    with ZipFile(previous) as old, ZipFile(partial,'w',compression=ZIP_STORED) as z:
        old_raw={k for k in old.namelist() if k.startswith('eye_tracking/sub-')}
        removed=old_raw-set(raw_files)
        assert not set(raw_files)-old_raw
        assert len(removed)==4*inf['phantom_left_eye_exports_removed']
        assert all('/' in k and re.search(r'_recording-eye2_physio(?:events)?\.(?:json|tsv\.gz)$',k) for k in removed)
        for k,f in sorted(raw_files.items()): z.write(f,k)
        for k in old.namelist():
            if k in old_raw or k in ('eye_tracking/README.md','eye_tracking/dataset_description.json'):
                continue
            before=old.getinfo(k)
            with old.open(before) as src,z.open(k,'w',force_zip64=True) as dst:
                shutil.copyfileobj(src,dst,length=2*1024*1024)
            after=z.getinfo(k)
            assert (before.CRC,before.file_size)==(after.CRC,after.file_size), k
        desc=json.loads(old.read('eye_tracking/dataset_description.json'))
        desc['GeneratedBy'][0]['Description']='Raw gaze re-exported from original EyeLink EDF using Pyxations with recording-block fix. Existing derivatives are unchanged.'
        z.writestr('eye_tracking/dataset_description.json',json_data(desc))
        z.writestr('eye_tracking/README.md', '''# PCS Eye-Tracking BIDS: raw re-export

The raw gaze was regenerated from the original EDFs with EDF2ASC and the
EyeLink START/END-aware Pyxations reader. The raw timestamp remains in ms on the
tracker clock. Task-level `onset` is search start in seconds relative to the
first raw sample of the session; `duration` is the measured search interval.
No gaps were interpolated. Ten sessions recorded only the left eye and two
recorded only the right eye; the older exporter created false left-eye
recordings for those two sessions. The raw
device event files preserve tracker-clock timing with free text redacted.
Unpaired trailing search starts remain device messages only.

The derivatives and 9,176-trial analysis index are unchanged byte-for-byte
from the previous staged package. This is a local candidate until the official
BIDS validator and release checks have been completed. No original EDFs,
logs or old participant identifiers are included.
''')
        z.writestr('eye_tracking/code/reexport_pcs_raw_bids.py',Path(__file__).read_bytes())
        z.writestr('eye_tracking/code/prepare_zenodo_eye_candidate.py',
                   Path(prepare_zenodo_eye_candidate.__file__).read_bytes())
    with ZipFile(partial) as result:
        if result.testzip() is not None: raise ValueError('ZIP checksum failure after packaging')
    final=out/ZIP_NAME
    partial.replace(final)
    save_json(out/'reexport_summary.json',inf|dict(zip_file=ZIP_NAME,sha256=hash_file(final)))


def run(source, previous, converter, out, limit):
    out.mkdir(parents=True,exist_ok=True); home=out/'rebuilt_raw'
    home.mkdir(exist_ok=True)
    status_path=out/'status.json'
    legacy=source/'youtube_detection_dataset'
    edfs={f.stem.casefold():f for f in (source/'youtube_detection').glob('*.EDF')}
    native_hashes={Path(x['original']).name.casefold():x['sha256'] for x in
                   json.loads((source/'edf-archive-manifest.json').read_bytes())['recordings']}
    status=dict(state='running',completed_sessions=0,total_sessions=124)
    save_json(status_path,status)
    try:
        with ZipFile(previous) as z:
            sessions=sorted(x for x in z.namelist() if x.startswith('eye_tracking/sub-') and x.endswith('_events.tsv'))
            assert len(sessions)==124
            verify=[]
            for member in sessions[:limit]:
                status['current_session']=Path(member).name.removesuffix('_task-visualsearch_events.tsv')
                save_json(status_path,status)
                verify.append(convert_session(z,member,legacy,home,edfs,native_hashes,converter,out))
                status['completed_sessions']=len(verify)
                save_json(status_path,status)
                print(f"{status['completed_sessions']}/124: {status['current_session']}",flush=True)
        if limit is not None and limit<124:
            save_json(status_path,status|dict(state='pilot_complete')); return
        assert (len(verify),sum(x['eyes']==['left'] for x in verify),sum(x['eyes']==['right'] for x in verify),
                sum(x['retained_trials'] for x in verify),sum(x['completed_trials'] for x in verify),
                sum(x['abandoned_trailing_start'] for x in verify))==(124,10,2,9176,11791,2)
        mismatches=sum(x['native_converter_samples'] not in (None,x['distinct_sample_times']) for x in verify)
        missing_converter_count=sum(x['native_converter_samples'] is None for x in verify)
        summary=dict(raw_sessions=124,raw_eye_files=sum(len(x['eyes']) for x in verify),
                     monocular_left_sessions=10,monocular_right_sessions=2,
                     phantom_left_eye_exports_removed=sum(x.get('removed_phantom_left_eye',False) for x in verify),
                     completed_search_marker_pairs=11791,retained_trials=9176,
                     native_sample_count_disagreements=mismatches,missing_converter_count=missing_converter_count,
                     official_bids_validation='not yet run',derivatives='ZIP CRC and size unchanged')
        save_json(status_path,status|dict(state='assembling_candidate'))
        pack(previous,home,out,summary)
        save_json(status_path,status|dict(state='complete_pending_validation',report='reexport_summary.json'))
    except Exception as exc:
        save_json(status_path,status|dict(state='failed',error=str(exc)))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('source','previous','converter','out'):p.add_argument(arg,type=Path)
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    run(a.source,a.previous,a.converter,a.out,a.limit)
