"""
Image Encryption and Decryption Implementation
Based on chaos-based encryption scheme with matrix scrambling and diffusion
"""

import numpy as np
from PIL import Image
from chaotic_maps import SINCUMap, LogisticMap


class ChaosImageEncryption:
    """
    Chaos-based Image Encryption System
    
    Implements:
    1. Confusion: Matrix scrambling using SINCU chaotic map
    2. Diffusion: Pixel-level encryption with XOR and modular operations
    """
    
    def __init__(self, sincu_params=None, logistic_params=None):
        """
        Initialize encryption system with chaotic map parameters
        
        Args:
            sincu_params: Dict with keys 'x0', 'K', 'a' for SINCU map
            logistic_params: Dict with keys 'x0', 'r' for Logistic map
        """
        # Default parameters from the paper (for Red channel example)
        if sincu_params is None:
            sincu_params = {'x0': 0.7285, 'K': 0.9987, 'a': 8.9340}
        if logistic_params is None:
            logistic_params = {'x0': 0.6518, 'r': 3.9945}
            
        self.sincu = SINCUMap(**sincu_params)
        self.logistic = LogisticMap(**logistic_params)
        
    def scramble_matrix(self, image_array):
        """
        Confusion stage: Scramble image using SINCU chaotic map
        
        Args:
            image_array: 2D numpy array representing one color channel
            
        Returns:
            Scrambled 2D array
        """
        height, width = image_array.shape
        total_pixels = height * width
        
        # Generate permutation sequence using SINCU map
        self.sincu.reset()
        perm_indices = self.sincu.generate_permutation_sequence(total_pixels)
        
        # Flatten, permute, and reshape
        flat_image = image_array.flatten()
        scrambled_flat = flat_image[perm_indices]
        scrambled_image = scrambled_flat.reshape((height, width))
        
        return scrambled_image, perm_indices
    
    def descramble_matrix(self, scrambled_array, perm_indices):
        """
        Reverse confusion: Descramble image using saved permutation indices
        
        Args:
            scrambled_array: Scrambled 2D array
            perm_indices: Original permutation indices
            
        Returns:
            Descrambled 2D array
        """
        height, width = scrambled_array.shape
        
        # Flatten and reverse permutation
        flat_scrambled = scrambled_array.flatten()
        
        # Create inverse permutation
        inverse_perm = np.argsort(perm_indices)
        descrambled_flat = flat_scrambled[inverse_perm]
        
        descrambled_image = descrambled_flat.reshape((height, width))
        
        return descrambled_image
    
    def diffusion_encrypt(self, scrambled_array):
        """
        Diffusion stage: Encrypt pixels using XOR and modular operations
        
        From paper Equation (14):
        c_i = (p_i XOR k_i) + c_(i-1) + k_i mod 256  [if control_bit = 1]
        c_i = (p_i + c_(i-1) + k_i) mod 256          [if control_bit = 0]
        
        Args:
            scrambled_array: 2D array after confusion stage
            
        Returns:
            Encrypted 2D array
        """
        height, width = scrambled_array.shape
        total_pixels = height * width
        
        # Generate key stream and control bits
        self.logistic.reset()
        key_stream = self.logistic.generate_key_stream(total_pixels)
        control_bits = self.logistic.generate_control_bits(total_pixels)
        
        # Flatten for sequential processing
        flat_scrambled = scrambled_array.flatten().astype(np.int32)
        cipher = np.zeros(total_pixels, dtype=np.uint8)
        
        # First pixel encryption (c_0)
        if control_bits[0] == 1:
            cipher[0] = ((flat_scrambled[0] ^ key_stream[0]) + key_stream[0]) % 256
        else:
            cipher[0] = (flat_scrambled[0] + key_stream[0]) % 256
        
        # Encrypt remaining pixels with diffusion
        for i in range(1, total_pixels):
            p_i = flat_scrambled[i]
            k_i = key_stream[i]
            c_prev = cipher[i-1]
            
            if control_bits[i] == 1:
                # XOR operation when control bit is 1
                cipher[i] = ((p_i ^ k_i) + c_prev + k_i) % 256
            else:
                # Addition operation when control bit is 0
                cipher[i] = (p_i + c_prev + k_i) % 256
        
        # Reshape back to 2D
        cipher_image = cipher.reshape((height, width))
        
        return cipher_image, key_stream, control_bits
    
    def diffusion_decrypt(self, cipher_array, key_stream, control_bits):
        """
        Reverse diffusion: Decrypt pixels
        
        From paper Equation (15):
        p_i = (c_i - c_(i-1) - k_i) XOR k_i mod 256  [if control_bit = 1]
        p_i = (c_i - c_(i-1) - k_i) mod 256          [if control_bit = 0]
        
        Args:
            cipher_array: Encrypted 2D array
            key_stream: Key stream used in encryption
            control_bits: Control bits used in encryption
            
        Returns:
            Decrypted (scrambled) 2D array
        """
        height, width = cipher_array.shape
        total_pixels = height * width
        
        # Flatten for sequential processing
        flat_cipher = cipher_array.flatten().astype(np.int32)
        plain = np.zeros(total_pixels, dtype=np.uint8)
        
        # Decrypt first pixel
        if control_bits[0] == 1:
            plain[0] = ((flat_cipher[0] - key_stream[0]) % 256) ^ key_stream[0]
        else:
            plain[0] = (flat_cipher[0] - key_stream[0]) % 256
        
        # Decrypt remaining pixels
        for i in range(1, total_pixels):
            c_i = flat_cipher[i]
            c_prev = flat_cipher[i-1]
            k_i = key_stream[i]
            
            if control_bits[i] == 1:
                # Reverse XOR operation
                temp = (c_i - c_prev - k_i) % 256
                plain[i] = temp ^ k_i
            else:
                # Reverse addition operation
                plain[i] = (c_i - c_prev - k_i) % 256
        
        # Reshape back to 2D
        plain_image = plain.reshape((height, width))
        
        return plain_image
    
    def encrypt_channel(self, channel):
        """
        Encrypt a single color channel
        
        Args:
            channel: 2D numpy array (one color channel)
            
        Returns:
            Tuple: (encrypted_channel, encryption_data)
        """
        # Stage 1: Confusion (Scrambling)
        scrambled, perm_indices = self.scramble_matrix(channel)
        
        # Stage 2: Diffusion (Encryption)
        encrypted, key_stream, control_bits = self.diffusion_encrypt(scrambled)
        
        # Store encryption data for decryption
        encryption_data = {
            'perm_indices': perm_indices,
            'key_stream': key_stream,
            'control_bits': control_bits
        }
        
        return encrypted, encryption_data
    
    def decrypt_channel(self, encrypted_channel, encryption_data):
        """
        Decrypt a single color channel
        
        Args:
            encrypted_channel: 2D numpy array (encrypted channel)
            encryption_data: Dict containing decryption keys
            
        Returns:
            Decrypted 2D array
        """
        # Stage 1: Reverse Diffusion
        scrambled = self.diffusion_decrypt(
            encrypted_channel,
            encryption_data['key_stream'],
            encryption_data['control_bits']
        )
        
        # Stage 2: Reverse Confusion (Descrambling)
        decrypted = self.descramble_matrix(scrambled, encryption_data['perm_indices'])
        
        return decrypted
    
    def encrypt_image(self, image_path):
        """
        Encrypt a color image
        
        Args:
            image_path: Path to input image file
            
        Returns:
            Tuple: (encrypted_image_array, encryption_data_dict)
        """
        # Load image
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img)
        
        height, width, channels = img_array.shape
        encrypted_img = np.zeros_like(img_array)
        encryption_data = {}
        
        # Encrypt each channel separately
        for c in range(channels):
            channel_name = ['R', 'G', 'B'][c]
            encrypted_channel, channel_data = self.encrypt_channel(img_array[:, :, c])
            encrypted_img[:, :, c] = encrypted_channel
            encryption_data[channel_name] = channel_data
        
        return encrypted_img, encryption_data
    
    def decrypt_image(self, encrypted_array, encryption_data):
        """
        Decrypt a color image
        
        Args:
            encrypted_array: Encrypted image array
            encryption_data: Dictionary with decryption keys
            
        Returns:
            Decrypted image array
        """
        height, width, channels = encrypted_array.shape
        decrypted_img = np.zeros_like(encrypted_array)
        
        # Decrypt each channel
        for c in range(channels):
            channel_name = ['R', 'G', 'B'][c]
            decrypted_channel = self.decrypt_channel(
                encrypted_array[:, :, c],
                encryption_data[channel_name]
            )
            decrypted_img[:, :, c] = decrypted_channel
        
        return decrypted_img


def save_image(image_array, filename):
    """Save numpy array as image file"""
    img = Image.fromarray(image_array.astype(np.uint8))
    img.save(filename)
    print(f"Image saved: {filename}")


if __name__ == "__main__":
    # Quick test
    print("Chaos-based Image Encryption System")
    print("=" * 50)
    
    # Create a test pattern
    test_img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    save_image(test_img, "test_pattern.png")
    
    # Initialize encryption system
    encryptor = ChaosImageEncryption()
    
    # Encrypt
    encrypted, enc_data = encryptor.encrypt_image("test_pattern.png")
    save_image(encrypted, "test_encrypted.png")
    
    # Decrypt
    decrypted = encryptor.decrypt_image(encrypted, enc_data)
    save_image(decrypted, "test_decrypted.png")
    
    # Verify
    if np.array_equal(test_img, decrypted):
        print("✓ Encryption/Decryption successful!")
    else:
        print("✗ Encryption/Decryption failed!")
