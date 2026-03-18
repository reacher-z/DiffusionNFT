from setuptools import setup, find_packages

setup(
    name="diffusion-nft",
    version="0.0.1",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "transformers>=4.40.0",
        "accelerate>=1.4.0",
        "diffusers>=0.33.1",

        "numpy>=1.26.4",
        "pandas>=2.2.0",
        "scipy>=1.15.0",
        "scikit-learn>=1.5.0",
        "scikit-image>=0.22.0",

        "albumentations>=1.4.0",
        "opencv-python>=4.10.0",
        "pillow>=10.4.0",

        "tqdm>=4.67.0",
        "wandb>=0.18.0",
        "pydantic>=2.10.0",
        "requests",
        "matplotlib>=3.9.0",

        "deepspeed>=0.16.0",
        "peft>=0.10.0",
        "bitsandbytes>=0.45.0",

        "aiohttp>=3.11.0",
        "fastapi>=0.115.0",
        "uvicorn>=0.34.0",

        "huggingface-hub>=0.29.0",
        "datasets>=3.3.0",
        "tokenizers>=0.19.0",

        "einops>=0.8.0",
        "nvidia-ml-py>=12.0",
        "absl-py",
        "ml_collections",
        "sentencepiece",
    ],
    extras_require={
        "dev": [
            "ipython==8.34.0",
            "black==24.2.0",
            "pytest==8.2.0"
        ]
    }
)