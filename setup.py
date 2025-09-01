from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="vlm-music-generation",
    version="0.1.0",
    author="Abu Mohammad Taief",
    author_email="your.email@example.com",
    description="Multi-modal AI framework for music generation using Vision-Language-Audio models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/MaidenTaief/VLM_Music_Gen",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Multimedia :: Sound/Audio",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "vlm-music-train=scripts.train:main",
            "vlm-music-generate=scripts.generate:main",
            "vlm-music-preprocess=scripts.preprocess:main",
        ],
    },
)
