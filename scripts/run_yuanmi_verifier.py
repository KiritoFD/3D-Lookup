"""Run the two frozen Flash arms. Deliberately no retries or shared chat context."""
import argparse
from pathlib import Path
import urllib.request

from scripts.score_yuanmi_review import case_map
from stele3d.adapter import Qwen
from stele3d.geometry import sha_file
from stele3d.review_transport import execute,read


def main():
    p=argparse.ArgumentParser()
    for name in ("draft","verifier","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--endpoint",required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--allow-remote",action="store_true")
    a=p.parse_args()
    draft=read(a.draft)
    lock=read(Path(__file__).resolve().parents[1]/"docs/06-artifacts/experiment-json/yuanmi/yuanmi_holdout_lock_v1.json")
    if draft["input_manifest_sha256"]!=lock["input_manifest_sha256"]:
        raise ValueError("Draft input differs from the preregistered trial")
    client=Qwen(a.endpoint,a.model,allow_remote=a.allow_remote)
    def send(body,request_id):
        headers={"Content-Type":"application/json","X-Client-Request-Id":request_id}
        if client.key:
            headers["Authorization"]="Bearer "+client.key
        with client.opener.open(urllib.request.Request(client.url,data=body,headers=headers),
                                timeout=client.timeout) as f:
            return f.read()
    execute(a.verifier,case_map(draft),draft["input_manifest_sha256"],sha_file(a.draft),a.out,a.model,send)


if __name__=="__main__":
    main()
