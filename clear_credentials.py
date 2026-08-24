"""
clear_credentials.py
======================
Removes the saved Irembo login from this device (deletes credentials.enc).
The encryption key stays in the OS keychain / fallback key file — that's
harmless, it's reused automatically the next time credentials are saved.

Usage:
    python3 clear_credentials.py
"""

import credential_vault as vault

if __name__ == "__main__":
    if not vault.has_credentials():
        print("No credentials are currently saved on this device.")
    else: 
        vault.clear_credentials()
        print("Saved Irembo credentials have been removed from this device.")