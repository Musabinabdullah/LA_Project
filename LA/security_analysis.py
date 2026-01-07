"""
Security Analysis Functions
Implements histogram, entropy, correlation, MSE, and PSNR analyses
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr


def calculate_entropy(image_array):
    """
    Calculate Shannon entropy of an image
    
    H(s) = -sum(P(s_i) * log2(P(s_i)))
    
    Ideal value for encrypted images: 8.0 (for 256 gray levels)
    
    Args:
        image_array: 2D numpy array
        
    Returns:
        Entropy value
    """
    # Calculate histogram
    hist, _ = np.histogram(image_array.flatten(), bins=256, range=(0, 256))
    
    # Calculate probabilities
    prob = hist / hist.sum()
    
    # Remove zero probabilities
    prob = prob[prob > 0]
    
    # Calculate entropy
    entropy = -np.sum(prob * np.log2(prob))
    
    return entropy


def calculate_correlation(image_array, direction='horizontal'):
    """
    Calculate correlation coefficient between adjacent pixels
    
    Args:
        image_array: 2D numpy array
        direction: 'horizontal', 'vertical', or 'diagonal'
        
    Returns:
        Correlation coefficient
    """
    if direction == 'horizontal':
        x = image_array[:, :-1].flatten()
        y = image_array[:, 1:].flatten()
    elif direction == 'vertical':
        x = image_array[:-1, :].flatten()
        y = image_array[1:, :].flatten()
    elif direction == 'diagonal':
        x = image_array[:-1, :-1].flatten()
        y = image_array[1:, 1:].flatten()
    else:
        raise ValueError("Direction must be 'horizontal', 'vertical', or 'diagonal'")
    
    # Calculate correlation
    if len(x) > 0 and len(y) > 0:
        correlation, _ = pearsonr(x, y)
        return correlation
    else:
        return 0.0


def calculate_mse(image1, image2):
    """
    Calculate Mean Square Error between two images
    
    MSE = (1/(M*N)) * sum((C(i,j) - P(i,j))^2)
    
    Larger MSE means better encryption (more difference from original)
    
    Args:
        image1: First image array
        image2: Second image array
        
    Returns:
        MSE value
    """
    mse = np.mean((image1.astype(float) - image2.astype(float)) ** 2)
    return mse


def calculate_psnr(image1, image2, max_pixel=255):
    """
    Calculate Peak Signal-to-Noise Ratio
    
    PSNR = 20 * log10(Pmax / sqrt(MSE))
    
    Smaller PSNR means better encryption
    
    Args:
        image1: First image array
        image2: Second image array
        max_pixel: Maximum pixel value (default 255)
        
    Returns:
        PSNR value in dB
    """
    mse = calculate_mse(image1, image2)
    if mse == 0:
        return float('inf')
    
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr


def calculate_npcr(image1, image2):
    """
    Calculate Number of Pixels Change Rate
    
    NPCR = (number of different pixels / total pixels) * 100%
    
    Ideal value: ~99.6%
    
    Args:
        image1: First cipher image
        image2: Second cipher image (with slightly different key)
        
    Returns:
        NPCR percentage
    """
    different_pixels = np.sum(image1 != image2)
    total_pixels = image1.size
    npcr = (different_pixels / total_pixels) * 100
    return npcr


def calculate_uaci(image1, image2):
    """
    Calculate Unified Average Changing Intensity
    
    UACI = (1/(W*H)) * sum(|C1(i,j) - C2(i,j)| / 255) * 100%
    
    Ideal value: ~33.4%
    
    Args:
        image1: First cipher image
        image2: Second cipher image
        
    Returns:
        UACI percentage
    """
    diff = np.abs(image1.astype(float) - image2.astype(float))
    uaci = np.mean(diff / 255.0) * 100
    return uaci


def plot_histogram(image_array, title="Histogram", save_path=None):
    """
    Plot histogram for RGB channels
    
    Args:
        image_array: 3D numpy array (H x W x 3)
        title: Plot title
        save_path: Path to save the plot (optional)
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    colors = ['red', 'green', 'blue']
    channel_names = ['Red', 'Green', 'Blue']
    
    for i in range(3):
        axes[i].hist(image_array[:, :, i].flatten(), bins=256, range=(0, 256), 
                     color=colors[i], alpha=0.7)
        axes[i].set_title(f'{channel_names[i]} Channel')
        axes[i].set_xlabel('Pixel Intensity')
        axes[i].set_ylabel('Frequency')
        axes[i].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Histogram saved: {save_path}")
    
    plt.show()


def plot_correlation_distribution(image_array, direction='diagonal', title="Correlation", 
                                   save_path=None, sample_size=2000):
    """
    Plot correlation distribution between adjacent pixels
    
    Args:
        image_array: 2D numpy array (single channel)
        direction: 'horizontal', 'vertical', or 'diagonal'
        title: Plot title
        save_path: Path to save the plot
        sample_size: Number of pixel pairs to plot
    """
    if direction == 'horizontal':
        x = image_array[:, :-1].flatten()
        y = image_array[:, 1:].flatten()
    elif direction == 'vertical':
        x = image_array[:-1, :].flatten()
        y = image_array[1:, :].flatten()
    else:  # diagonal
        x = image_array[:-1, :-1].flatten()
        y = image_array[1:, 1:].flatten()
    
    # Sample for plotting
    if len(x) > sample_size:
        indices = np.random.choice(len(x), sample_size, replace=False)
        x = x[indices]
        y = y[indices]
    
    correlation, _ = pearsonr(x, y)
    
    plt.figure(figsize=(8, 8))
    plt.scatter(x, y, alpha=0.5, s=1)
    plt.xlabel('Pixel value at position (i, j)')
    plt.ylabel(f'Adjacent pixel value ({direction})')
    plt.title(f'{title}\nCorrelation: {correlation:.6f}')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 255)
    plt.ylim(0, 255)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Correlation plot saved: {save_path}")
    
    plt.show()


def comprehensive_analysis(plain_image, cipher_image, channel_idx=0):
    """
    Perform comprehensive security analysis
    
    Args:
        plain_image: Original image array (H x W x 3)
        cipher_image: Encrypted image array (H x W x 3)
        channel_idx: Which channel to analyze (0=R, 1=G, 2=B)
        
    Returns:
        Dictionary with all analysis results
    """
    results = {}
    channel_name = ['Red', 'Green', 'Blue'][channel_idx]
    
    print(f"\n{'='*60}")
    print(f"Security Analysis - {channel_name} Channel")
    print(f"{'='*60}")
    
    # Entropy Analysis
    plain_entropy = calculate_entropy(plain_image[:, :, channel_idx])
    cipher_entropy = calculate_entropy(cipher_image[:, :, channel_idx])
    results['plain_entropy'] = plain_entropy
    results['cipher_entropy'] = cipher_entropy
    
    print(f"\n1. Entropy Analysis:")
    print(f"   Plain image entropy:  {plain_entropy:.6f}")
    print(f"   Cipher image entropy: {cipher_entropy:.6f}")
    print(f"   Ideal value: 8.0 (Higher is better)")
    
    # Correlation Analysis
    directions = ['horizontal', 'vertical', 'diagonal']
    results['correlations'] = {}
    
    print(f"\n2. Correlation Analysis:")
    for direction in directions:
        plain_corr = calculate_correlation(plain_image[:, :, channel_idx], direction)
        cipher_corr = calculate_correlation(cipher_image[:, :, channel_idx], direction)
        results['correlations'][direction] = {
            'plain': plain_corr,
            'cipher': cipher_corr
        }
        print(f"   {direction.capitalize():12s} - Plain: {plain_corr:7.4f}, "
              f"Cipher: {cipher_corr:7.4f}")
    
    # MSE and PSNR
    mse = calculate_mse(plain_image[:, :, channel_idx], cipher_image[:, :, channel_idx])
    psnr = calculate_psnr(plain_image[:, :, channel_idx], cipher_image[:, :, channel_idx])
    results['mse'] = mse
    results['psnr'] = psnr
    
    print(f"\n3. MSE and PSNR Analysis:")
    print(f"   MSE:  {mse:.2f} (Higher is better, >9555 is good)")
    print(f"   PSNR: {psnr:.4f} dB (Lower is better, <8.39 is good)")
    
    print(f"\n{'='*60}\n")
    
    return results


if __name__ == "__main__":
    # Test with random images
    print("Security Analysis Module - Test")
    
    plain = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
    cipher = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
    
    entropy = calculate_entropy(cipher)
    print(f"Entropy: {entropy:.6f}")
    
    corr = calculate_correlation(plain, 'horizontal')
    print(f"Correlation: {corr:.6f}")
    
    mse = calculate_mse(plain, cipher)
    psnr = calculate_psnr(plain, cipher)
    print(f"MSE: {mse:.2f}, PSNR: {psnr:.4f} dB")
