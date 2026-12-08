"""Download cp312 wheels of FRIGID's dependencies (same versions as heliosli wheels313) for the P505 image."""
import subprocess, sys
from pathlib import Path
print(sys.version)
REQS = ['accelerate==1.15.0', 'aiohappyeyeballs==2.7.1', 'aiohttp==3.14.5', 'aiosignal==1.4.0', 'annotated_doc==0.0.5', 'annotated_types==0.8.0', 'antlr4_python3_runtime==4.9.3', 'anyio==4.15.1', 'attrs==26.1.0', 'autograd==1.9.1', 'autograd_gamma==0.5.0', 'bionemo_moco==0.0.2.1', 'certifi==2026.10.23', 'charset_normalizer==3.5.2', 'click==8.5.0', 'contourpy==1.3.3', 'cwevals==0.0.1b1', 'cycler==0.12.1', 'datamol==0.12.5', 'datasets==2.18.0', 'dill==0.3.8', 'distro==1.9.0', 'einops==0.7.0', 'evaluate==0.4.6', 'fonttools==4.68.0', 'formulaic==1.2.2', 'frozenlist==1.8.0', 'fsspec==2024.2.0', 'googleapis_common_protos==1.76.0', 'h11==0.16.0', 'hf_xet==1.8.0', 'httpcore==1.0.9', 'httpx==0.28.1', 'huggingface_hub==0.36.2', 'hydra_core==1.3.2', 'idna==3.20', 'importlib_resources==7.1.0', 'interface_meta==2.0.1', 'jaxtyping==0.3.11', 'kiwisolver==1.5.1', 'lifelines==0.30.3', 'lightning==2.5.1', 'lightning_utilities==0.15.3', 'loguru==0.7.3', 'markdown_it_py==4.2.0', 'matplotlib==3.11.2', 'mdurl==0.1.2', 'multidict==7.2.1', 'multiprocess==0.70.16', 'ngboost==0.3.12', 'omegaconf==2.3.0', 'opentelemetry_api==1.45.2', 'opentelemetry_exporter_http_transport==0.66b2', 'opentelemetry_exporter_otlp_common==0.66b2', 'opentelemetry_exporter_otlp_proto_common==1.45.2', 'opentelemetry_exporter_otlp_proto_http==1.45.2', 'opentelemetry_proto==1.45.2', 'opentelemetry_sdk==1.45.2', 'opentelemetry_semantic_conventions==0.66b2', 'packaging==24.2', 'pandas==2.3.3', 'platformdirs==4.14.0', 'pot==0.9.7.post1', 'propcache==0.5.4', 'protobuf==7.36.2', 'psutil==7.2.2', 'pyarrow_hotfix==0.7', 'pydantic==2.14.2', 'pydantic_core==2.50.2', 'pygments==2.21.0', 'pyparsing==3.3.3', 'pytorch_lightning==2.6.6', 'pytz==2026.6', 'pyyaml==6.0.3', 'regex==2026.9.29', 'requests==2.34.2', 'rich==15.0.0', 'safe_mol==0.1.13', 'safetensors==0.8.0', 'scipy==1.17.1', 'selfies==2.2.0', 'shellingham==1.5.4', 'sniffio==1.3.1', 'tokenizers==0.22.2', 'tqdm==4.70.1', 'transformers==4.56.2', 'typer==0.27.3', 'typing_inspection==0.4.4', 'universal_pathlib==0.2.6', 'urllib3==2.8.0', 'wadler_lindig==0.1.8', 'wandb==0.31.0', 'wrapt==2.6.0.dev1', 'xxhash==4.0.2', 'yarl==1.25.1']
out = Path('/kaggle/working/wheels312'); out.mkdir(parents=True, exist_ok=True)
bad = []
for r in REQS:
    base = [sys.executable, '-m', 'pip', 'download', '--no-deps', '--only-binary', ':all:', '-d', str(out), '-q']
    if subprocess.run(base + [r]).returncode != 0:
        # sdist-only release (pure Python): build the wheel for the exact version
        ok = subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-deps', '-w', str(out), '-q', r]).returncode == 0
        bad.append((r, 'built-from-sdist' if ok else 'FAILED'))
print('wheels', len(list(out.glob('*.whl'))))
print('issues', bad)
