# Chaos-Based Image Encryption System

## Overview
This project implements a **chaos-based color image encryption algorithm** based on the research paper:
**"An efficient color image encryption scheme based on a matrix scrambling method and a new hybrid chaotic map"** by Hidayet Ogras (2021).

## Features
- **SINCU Chaotic Map**: New hybrid chaotic map with enhanced randomness
- **Logistic Map**: Used for control bit generation
- **Matrix Scrambling**: Efficient confusion operation without iteration
- **Diffusion Encryption**: XOR and modular arithmetic for pixel encryption
- **Security Analysis**: Histogram, entropy, and correlation analysis

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
python main.py
```

This will:
1. Encrypt a sample image (or use your own)
2. Perform security analysis
3. Decrypt the image
4. Display results

## Key Security Features
- Large key space (2^212)
- High entropy (close to 8.0 for encrypted images)
- Low correlation between adjacent pixels
- Resistance to differential attacks

## Project Structure
- `chaotic_maps.py`: Implementation of SINCU and Logistic chaotic maps
- `image_encryption.py`: Core encryption/decryption algorithms
- `security_analysis.py`: Histogram, entropy, and correlation analysis
- `main.py`: Main demo script

## References
Ogras, H. (2021). An efficient color image encryption scheme based on a matrix scrambling method and a new hybrid chaotic map. Cogent Engineering, 8(1), 1940638.
