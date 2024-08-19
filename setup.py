from setuptools import setup, find_packages

setup(
    name="cross-modal-tokenizer",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "torchvision>=0.15.0",
        "transformers>=4.35.0",
        "numpy>=1.24.0",
        "librosa>=0.10.0",
        "einops>=0.6.1",
        "omegaconf>=2.3.0",
    ],
)
