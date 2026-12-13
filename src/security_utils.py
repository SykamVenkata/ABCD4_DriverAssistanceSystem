# security_utils.py

from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad
from Crypto.Hash import SHA256
from Crypto.Random import get_random_bytes
import base64
import os

# Ensure the ENCRYPTION_KEY is correctly set
_key = os.getenv('ENCRYPTION_KEY')
if not _key:
    raise RuntimeError('Set ENCRYPTION_KEY (32+ characters) in your environment or .env file')
ENCRYPTION_KEY = _key[:32].encode()

def encrypt_frame(frame_data):
    """
    Encrypts the given frame data with AES.
    """
    cipher = AES.new(ENCRYPTION_KEY, AES.MODE_CBC)
    iv = cipher.iv
    # Ensure frame_data is padded to the block size of AES (16 bytes)
    padded_data = pad(frame_data, AES.block_size)
    encrypted_data = cipher.encrypt(padded_data)
    return base64.b64encode(iv + encrypted_data).decode()

def decrypt_frame(encrypted_data):
    """
    Decrypts the given encrypted data with AES.
    """
    data = base64.b64decode(encrypted_data)
    iv = data[:16]
    cipher = AES.new(ENCRYPTION_KEY, AES.MODE_CBC, iv)
    decrypted_data = unpad(cipher.decrypt(data[16:]), AES.block_size)
    return decrypted_data

def generate_frame_hash(frame_data):
    """
    Generates SHA-256 hash for the frame to verify integrity.
    """
    sha = SHA256.new()
    sha.update(frame_data)
    return sha.hexdigest()

