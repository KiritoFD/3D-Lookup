"""Extract only the two pinned W3Dge v1 ZIP members (CC BY 4.0).

Ranges and CRC32 are from Zenodo's ZIP64 central directory. A wrong or
updated archive cannot silently enter the benchmark: validate range, member
size, CRC and SHA-256. No full ZIP, sparse file or mesh is committed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import struct
from urllib.request import Request, urlopen
from urllib.error import URLError
import zlib

SIZE = 9935486333
URL = "https://zenodo.org/records/20608307/files/Meshes_processed.zip"
MEMBERS = [
    ("000",36166042,10389876,51279324,0xc053fa8c,
     "e2a2469791fb8e0b8326c13797164cc64f8332a96bb5b67820988f30479af6e6"),
    ("001",160,12159285,59872545,0x91c32346,
     "33e465f1f55e365f376337a935d33234ab175c8efa4badfc069374f5587d1711"),
]


def fetch(a,b):
    expected = f"bytes {a}-{b}/{SIZE}"
    for attempt in range(2):
        try:
            request=Request(f"{URL}?download=1&slice={a}-{b}&attempt={attempt}",headers={"Range":f"bytes={a}-{b}"})
            with urlopen(request,timeout=35) as response:
                if response.status!=206 or response.headers.get("Content-Range")!=expected:
                    raise ValueError("Expected exact pinned HTTP 206 range; refusing body")
                block=response.read(b-a+2)
                if len(block)==b-a+1:
                    return block
        except (URLError,TimeoutError,ConnectionError):
            pass
    if b-a+1>262144:
        mid=(a+b)//2
        return fetch(a,mid)+fetch(mid+1,b)
    raise OSError(f"Cannot fetch range {a}-{b}")


def member(row):
    sid,start,csize,size,crc,digest=row
    name=f"1-{sid}_GMCF_r1.00_n4_v256.volume.ply"
    entry=f"Meshes_processed/1/{name}".encode()
    header=fetch(start,start+29)
    signature,_,_,method,_,_,_,_,_,name_len,xlen=struct.unpack("<I5H3I2H",header)
    if signature!=0x04034b50 or method!=8 or name_len!=len(entry) or xlen>1024:
        raise ValueError("Unexpected local ZIP member header")
    if fetch(start+30,start+29+name_len)!=entry:
        raise ValueError("Unexpected ZIP member name")
    offset=start+30+name_len+xlen
    step=1<<20
    with ThreadPoolExecutor(max_workers=4) as pool:
        blocks=pool.map(lambda a:fetch(a,min(a+step,offset+csize)-1),range(offset,offset+csize,step))
        decoder=zlib.decompressobj(-zlib.MAX_WBITS)
        data=bytearray()
        for block in blocks:
            data.extend(decoder.decompress(block,size-len(data)+1))
            if len(data)>size or decoder.unconsumed_tail:
                raise ValueError("Unexpected inflated size")
    if (not decoder.eof or decoder.unused_data or len(data)!=size or zlib.crc32(data)!=crc or
            sha256(data).hexdigest()!=digest):
        raise ValueError("Zip member validation failed")
    return name,data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for row in MEMBERS:
        name,data=member(row)
        with (a.out/name).open("xb") as f:
            f.write(data)
        print(name,len(data),row[-1],flush=True)
