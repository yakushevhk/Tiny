#!/usr/bin/env python3
"""Generate a compact CycloneDX-style SBOM for pinned Tiny dependencies."""
import json, subprocess
from pathlib import Path

def cargo_components():
    p=subprocess.run(["cargo","metadata","--format-version","1","--manifest-path","bridge/Cargo.toml","--locked"],capture_output=True,text=True,check=True)
    data=json.loads(p.stdout)
    out=[]
    for pkg in sorted(data["packages"],key=lambda x:(x["name"],x["version"])):
        out.append({"type":"library","name":pkg["name"],"version":pkg["version"],"licenses":([{"license":{"name":pkg["license"]}}] if pkg.get("license") else []),"purl":f"pkg:cargo/{pkg['name']}@{pkg['version']}","scope":"required"})
    return out

def main():
    blood_lock=Path("package.lock").read_text() if Path("package.lock").exists() else ""
    components=[
      {"type":"application","name":"tiny","version":"0.1.0","licenses":[{"license":{"name":"Apache-2.0"}}]},
      {"type":"tool","name":"blood","version":"0.0.26","licenses":[],"hashes":[{"alg":"SHA-256","content":"48d8559540831112ae35d5699db990eec5176566eee8e3ac29505fd34e62c1e6"}],"notes":"linux-x86_64 official release archive"},
      {"type":"library","name":"wgpu-native","version":"29.0.1.1","licenses":[],"hashes":[{"alg":"SHA-256","content":"95a4d90c071005a98d03eab348beaa6b07e16eb00d1dcdb9f8348f75eb97ec5a"}],"notes":"locally computed zip hash; upstream release does not publish a checksum asset"},
      {"type":"data","name":"TinyASR en-ru-uk.tzf","version":"c2e03f26442ab2e4b9e14c3919a85eede2f86d84","licenses":[{"license":{"name":"Apache-2.0"}}],"hashes":[{"alg":"SHA-256","content":"78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69"}]},
      {"type":"data","name":"silero_vad.onnx","licenses":[{"license":{"name":"MIT"}}],"hashes":[{"alg":"SHA-256","content":"f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"}]},
      {"type":"data","name":"tinypar.tpar","licenses":[{"license":{"name":"Apache-2.0"}}],"hashes":[{"alg":"SHA-256","content":"0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9"}]},
      {"type":"data","name":"piper ru_RU-dmitri-medium","licenses":[{"license":{"name":"CC0"}}],"scope":"optional","hashes":[{"alg":"SHA-256","content":"9ed9941bac7373f2ec1be36627e0e71a349a59ca5522d4363fd50701db05193a"}]},
      {"type":"data","name":"piper en_US-libritts_r-medium","licenses":[{"license":{"name":"CC-BY-4.0"}}],"scope":"optional","hashes":[{"alg":"SHA-256","content":"10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195"}]},
      {"type":"data","name":"piper uk_UA-lada-medium","licenses":[{"license":{"name":"Apache-2.0"}}],"scope":"optional","hashes":[{"alg":"SHA-256","content":"12a880820fa1088643a46c8d483624ca7df7bdca945c3496f5f9fa4386c75317"}]},
    ] + cargo_components()
    sbom={"bomFormat":"CycloneDX","specVersion":"1.5","serialNumber":"urn:uuid:tiny-reproducible-sbom","version":1,"metadata":{"component":{"type":"application","name":"tiny","version":"0.1.0"}},"components":components,"externalReferences":[{"type":"vcs","url":"https://github.com/yakushevhk/Tiny"}],"notes":{"blood_package_lock_sha256_len":len(blood_lock),"models":"downloaded separately by scripts/download_models.py; not vendored"}}
    Path("SBOM.cyclonedx.json").write_text(json.dumps(sbom,indent=2,ensure_ascii=False)+"\n")
    print("wrote SBOM.cyclonedx.json",len(components),"components")
if __name__=="__main__": main()
