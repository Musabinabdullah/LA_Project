"""
Chaotic Maps Implementation
Based on the paper: "An efficient color image encryption scheme based on a matrix scrambling 
method and a new hybrid chaotic map" by Hidayet Ogras (2021)
"""

import numpy as np


class SINCUMap:
    """
    SINCU Chaotic Map - A new hybrid chaotic map combining SIN and Cubic functions
    
    Equation: x(n+1) = sin(K * pi * x(n)) + a * x(n)^3
    
    Parameters:
        x0: Initial value (0 < x0 < 1)
        K: Control parameter (typically 0.9 < K < 1)
        a: Control parameter (typically 8 < a < 30)
    """
    
    def __init__(self, x0=0.7285, K=0.9987, a=8.9340):
        """
        Initialize SINCU map with given parameters
        
        Args:
            x0: Initial condition (default from paper example)
            K: Control parameter K
            a: Control parameter a
        """
        self.x0 = x0
        self.K = K
        self.a = a
        self.current = x0
        
    def iterate(self, n=1):
        """
        Generate n iterations of the SINCU map
        
        Args:
            n: Number of iterations
            
        Returns:
            numpy array of generated values
        """
        sequence = np.zeros(n)
        x = self.current
        
        for i in range(n):
            # SINCU map equation: x(n+1) = sin(K * pi * x(n)) + a * x(n)^3
            x = np.sin(self.K * np.pi * x) + self.a * (x ** 3)
            
            # Normalize to keep in range [0, 1]
            x = x - np.floor(x)
            if x < 0:
                x = x + 1
                
            sequence[i] = x
            
        self.current = x
        return sequence
    
    def reset(self):
        """Reset the map to initial condition"""
        self.current = self.x0
        
    def generate_permutation_sequence(self, length):
        """
        Generate a permutation sequence for scrambling
        
        Args:
            length: Length of the sequence needed
            
        Returns:
            Array of integers representing permutation indices
        """
        chaotic_seq = self.iterate(length)
        # Convert chaotic sequence to permutation indices
        sorted_indices = np.argsort(chaotic_seq)
        return sorted_indices


class LogisticMap:
    """
    Logistic Map - Classic chaotic map for control bit generation
    
    Equation: x(n+1) = r * x(n) * (1 - x(n))
    
    Parameters:
        x0: Initial value (0 < x0 < 1)
        r: Control parameter (3.57 < r < 4 for chaotic behavior)
    """
    
    def __init__(self, x0=0.6518, r=3.9945):
        """
        Initialize Logistic map
        
        Args:
            x0: Initial condition
            r: Control parameter (typically 3.9 for maximum chaos)
        """
        self.x0 = x0
        self.r = r
        self.current = x0
        
    def iterate(self, n=1):
        """
        Generate n iterations of the Logistic map
        
        Args:
            n: Number of iterations
            
        Returns:
            numpy array of generated values
        """
        sequence = np.zeros(n)
        x = self.current
        
        for i in range(n):
            # Logistic map equation: x(n+1) = r * x(n) * (1 - x(n))
            x = self.r * x * (1 - x)
            sequence[i] = x
            
        self.current = x
        return sequence
    
    def reset(self):
        """Reset the map to initial condition"""
        self.current = self.x0
        
    def generate_control_bits(self, length):
        """
        Generate control bits (0 or 1) for encryption operations
        
        Args:
            length: Number of control bits needed
            
        Returns:
            Binary array (0s and 1s)
        """
        chaotic_seq = self.iterate(length)
        # Convert to binary: 1 if > 0.5, else 0
        control_bits = (chaotic_seq > 0.5).astype(int)
        return control_bits
    
    def generate_key_stream(self, length):
        """
        Generate key stream for encryption
        
        Args:
            length: Length of key stream needed
            
        Returns:
            Array of integers in range [0, 255]
        """
        chaotic_seq = self.iterate(length)
        # Scale to [0, 255] range
        key_stream = np.floor(chaotic_seq * 256).astype(np.uint8)
        return key_stream


def test_chaotic_maps():
    """Test function to demonstrate chaotic behavior"""
    print("Testing SINCU Map:")
    sincu = SINCUMap(x0=0.5, K=0.9987, a=8.9340)
    sequence = sincu.iterate(10)
    print(f"First 10 values: {sequence}")
    print(f"Range: [{sequence.min():.4f}, {sequence.max():.4f}]")
    
    print("\nTesting Logistic Map:")
    logistic = LogisticMap(x0=0.5, r=3.9945)
    sequence = logistic.iterate(10)
    print(f"First 10 values: {sequence}")
    
    control_bits = logistic.generate_control_bits(20)
    print(f"Control bits: {control_bits}")


if __name__ == "__main__":
    test_chaotic_maps()
