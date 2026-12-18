"""DGX entry point: anonymous patient number + entered date, schema 2026-12-15."""
import argparse
import json
import math
from pathlib import Path
from PineBioML.clinical import ClinicalDataset
from PineBioML.report.clinical_report import generate_report, export_docx, ModelOutputError


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--patient-id','--patient_id',type=int,required=True)
    parser.add_argument('--entered-date',required=True,help='YYYY-MM-DD; latest colonoscopy on or before this date')
    parser.add_argument('--summary-only',action='store_true',help='Validate and export anonymous summary without calling any model')
    parser.add_argument('--output-dir',type=Path,default=Path('clinical_reports'))
    parser.add_argument('--resume',action='store_true',help='Reuse matching, validated question checkpoints')
    parser.add_argument('--timeout-seconds',type=float,default=300.0,help='Model response timeout in seconds (default 300); SDK transport retries are disabled')
    args=parser.parse_args()
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error('--timeout-seconds must be positive and finite')
    dataset=ClinicalDataset()
    summary=dataset.summary(args.patient_id,args.entered_date)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    stem=f'Patient_{args.patient_id}_{summary["index_date"].replace("/", "-")}'
    if args.summary_only:
        path=args.output_dir/(stem+'_summary.json')
        path.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    else:
        checkpoint=args.output_dir/f'Patient_{args.patient_id}_entered_{summary["entered_date"].replace("/", "-")}_checkpoint.json'
        try:
            report=generate_report(args.patient_id,args.entered_date,dataset=dataset,
                                   progress=lambda message: print(message, flush=True),
                                   checkpoint_path=checkpoint,resume=args.resume,
                                   model_timeout_seconds=args.timeout_seconds)
        except ModelOutputError as error:
            parser.exit(1, f'{error}\n')
        path=args.output_dir/(stem+'.docx')
        export_docx(report,path)
        path.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(f'Patient {args.patient_id}: wrote {path}')

if __name__=='__main__':main()
