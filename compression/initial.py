"""Python script designed to compress english text losslessly with maximum efficiency"""
# This starts with a basic implementation of a ZIP algorithm

# EVOLVE-BLOCK-START
"""Python script to compress english text"""

"""
Simple LZ78 Compression Algorithm
"""

def compress(text):
    """
    Compress text using LZ78 algorithm.
    Returns list of (index, character) tuples.
    """
    dictionary = {}
    result = []
    current = ""
    dict_index = 1
    
    for char in text:
        current_plus = current + char
        
        if current_plus in dictionary:
            current = current_plus
        else:
            # Output (index of current, new character)
            index = dictionary.get(current, 0)
            result.append((index, char))
            
            # Add new entry to dictionary
            dictionary[current_plus] = dict_index
            dict_index += 1
            
            current = ""
    
    # Handle any remaining text
    if current:
        index = dictionary.get(current, 0)
        result.append((index, ''))
    
    return result


def decompress(compressed):
    """
    Decompress LZ78 compressed data.
    Takes list of (index, character) tuples.
    Returns original text.
    """
    dictionary = {0: ""}
    result = []
    dict_index = 1
    
    for index, char in compressed:
        # Get the string from dictionary and add new character
        entry = dictionary[index] + char
        result.append(entry)
        
        # Add to dictionary
        dictionary[dict_index] = entry
        dict_index += 1
    
    return ''.join(result)


# EVOLVE-BLOCK-END


def run_experiment(text: str):
    """
    Main experiment function called by the evaluator.
    Compresses text and returns (compressed_data, decompressed_text).
    
    The size calculation is done by the evaluator to prevent reward hacking.
    
    Args:
        text: The text to compress
        
    Returns:
        Tuple of (compressed_data, decompressed_text)
    """
    compressed_data = compress(text)
    decompressed_text = decompress(compressed_data)
    
    return compressed_data, decompressed_text


# Test the implementation
if __name__ == "__main__":
    import pickle
    
    # Test 1: Simple text
    text = "ABABABABABA"
    print(f"Original text: {text}")
    print(f"Original size: {len(text.encode('utf-8'))} bytes")
    
    compressed, decompressed = run_experiment(text)
    size_bytes = len(pickle.dumps(compressed))
    
    print(f"\nCompressed: {compressed}")
    print(f"Compressed size: {size_bytes} bytes ({len(compressed)} tuples)")
    print(f"Decompressed: {decompressed}")
    
    # Lossless check
    print(f"\nLossless check: {text == decompressed} ✓" if text == decompressed else "\nLossless check: False ✗")
    
    # Test 2: More complex text
    print("\n" + "="*60 + "\n")
    text2 = "the cat in the hat sat on the mat with the bat"
    print(f"Original text: {text2}")
    print(f"Original size: {len(text2.encode('utf-8'))} bytes")
    
    compressed2, decompressed2 = run_experiment(text2)
    size_bytes2 = len(pickle.dumps(compressed2))
    
    print(f"\nCompressed: {str(compressed2)[:50]}... (showing first 50 chars)")
    print(f"Compressed size: {size_bytes2} bytes ({len(compressed2)} tuples)")
    print(f"Decompressed: {decompressed2}")
    
    # Lossless check
    print(f"\nLossless check: {text2 == decompressed2} ✓" if text2 == decompressed2 else "\nLossless check: False ✗")
    
    # Test 3: Highly repetitive
    print("\n" + "="*60 + "\n")
    text3 = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    print(f"Original text: {text3}")
    print(f"Original size: {len(text3.encode('utf-8'))} bytes")
    
    compressed3, decompressed3 = run_experiment(text3)
    size_bytes3 = len(pickle.dumps(compressed3))
    
    print(f"\nCompressed: {compressed3}")
    print(f"Compressed size: {size_bytes3} bytes ({len(compressed3)} tuples)")
    print(f"Compression ratio: {len(text3.encode('utf-8')) / size_bytes3:.2f}x")
    
    print(f"\nLossless check: {text3 == decompressed3} ✓" if text3 == decompressed3 else "\nLossless check: False ✗")

