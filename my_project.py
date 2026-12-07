#!/usr/bin/env python3
import csv
import gc
import os
import platform
import statistics
import sys
import time

import cryptography
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import (
    ec, ed25519, mldsa, mlkem, padding, rsa, x25519,
)
from cryptography.hazmat.primitives.ciphers.aead import (
    AESGCM, AESGCMSIV, ChaCha20Poly1305,
)

# Parameters fixed by the project specification
RUNS = 101              # run 0 is the warm-up, runs 1..100 are measured
RSA_KEYGEN_RUNS = 21    # run 0 is the warm-up, runs 1..20 are measured
PUBLIC_EXPONENT = 65537
SIGN_MESSAGE_BYTES = 1024
AEAD_LENGTHS = (64, 1024, 16384, 1048576)
NONCE_BYTES = 12
HEADER = ["part", "algorithm", "operation", "message_bytes", "run",
          "nanoseconds"]


# Timing helper
def time_runs(op, n, prepare=None):
    clock = time.perf_counter_ns
    times = []
    gc.collect()
    gc.disable()  # keep the garbage collector from firing inside a run
    try:
        for _ in range(n):
            if prepare is None:
                t0 = clock()
                op()
                t1 = clock()
            else:
                arg = prepare()
                t0 = clock()
                op(arg)
                t1 = clock()
            times.append(t1 - t0)
    finally:
        gc.enable()
    return times


class Recorder:

    def __init__(self, path):
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file, lineterminator="\n")
        self.writer.writerow(HEADER)
        self.summary = []

    def record(self, part, algorithm, operation, message_bytes, times):
        for run, ns in enumerate(times):
            self.writer.writerow(
                [part, algorithm, operation, message_bytes, run, ns])
        self.file.flush()
        q = statistics.quantiles(times[1:], n=4)   # exclude warm-up
        median = statistics.median(times[1:])
        iqr = q[2] - q[0]
        self.summary.append(
            (part, algorithm, operation, message_bytes, median, iqr))
        print(f"  {part:9s} {algorithm:20s} {operation:12s} "
              f"{message_bytes:8d} B  median {median / 1e6:12.4f} ms  "
              f"IQR {iqr / 1e6:12.4f} ms", flush=True)

    def close(self):
        self.file.close()


# Part 1: key establishment (KEMs)
OAEP = padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()),
                    algorithm=hashes.SHA256(), label=None)


def rsa_oaep_kem(bits):
    def keygen():
        return rsa.generate_private_key(PUBLIC_EXPONENT, bits)

    def encapsulate(pub):
        secret = os.urandom(32)
        return secret, pub.encrypt(secret, OAEP)

    def decapsulate(priv, ct):
        return priv.decrypt(ct, OAEP)

    return keygen, encapsulate, decapsulate, RSA_KEYGEN_RUNS


def ecdh_kem(curve):
    def keygen():
        return ec.generate_private_key(curve)

    def encapsulate(pub):
        eph = ec.generate_private_key(curve)
        secret = eph.exchange(ec.ECDH(), pub)
        ct = eph.public_key().public_bytes(
            serialization.Encoding.X962,
            serialization.PublicFormat.UncompressedPoint)
        return secret, ct

    def decapsulate(priv, ct):
        eph_pub = ec.EllipticCurvePublicKey.from_encoded_point(curve, ct)
        return priv.exchange(ec.ECDH(), eph_pub)

    return keygen, encapsulate, decapsulate, RUNS


def x25519_kem():
    def keygen():
        return x25519.X25519PrivateKey.generate()

    def encapsulate(pub):
        eph = x25519.X25519PrivateKey.generate()
        secret = eph.exchange(pub)
        ct = eph.public_key().public_bytes_raw()
        return secret, ct

    def decapsulate(priv, ct):
        eph_pub = x25519.X25519PublicKey.from_public_bytes(ct)
        return priv.exchange(eph_pub)

    return keygen, encapsulate, decapsulate, RUNS


def mlkem_kem(private_cls):
    def keygen():
        return private_cls.generate()

    def encapsulate(pub):
        return pub.encapsulate()

    def decapsulate(priv, ct):
        return priv.decapsulate(ct)

    return keygen, encapsulate, decapsulate, RUNS


def kem_algorithms():
    return [
        ("RSA-OAEP-3072", rsa_oaep_kem(3072)),
        ("RSA-OAEP-7680", rsa_oaep_kem(7680)),
        ("ECDH-P-256", ecdh_kem(ec.SECP256R1())),
        ("ECDH-P-384", ecdh_kem(ec.SECP384R1())),
        ("ECDH-P-521", ecdh_kem(ec.SECP521R1())),
        ("X25519", x25519_kem()),
        ("ML-KEM-768", mlkem_kem(mlkem.MLKEM768PrivateKey)),
        ("ML-KEM-1024", mlkem_kem(mlkem.MLKEM1024PrivateKey)),
    ]


def bench_kems(rec):
    print("Key establishment", flush=True)
    for name, (keygen, encapsulate, decapsulate, keygen_runs) in \
            kem_algorithms():
        # keygen
        rec.record("kem", name, "keygen", 0, time_runs(keygen, keygen_runs))

        # One key pair and one ciphertext, made outside the timing
        priv = keygen()
        pub = priv.public_key()
        secret, ct = encapsulate(pub)
        assert decapsulate(priv, ct) == secret, f"{name}: KEM round trip"

        rec.record("kem", name, "encapsulate", 0,
                   time_runs(lambda: encapsulate(pub), RUNS))
        rec.record("kem", name, "decapsulate", 0,
                   time_runs(lambda: decapsulate(priv, ct), RUNS))


# Part 2: digital signatures
def rsa_pss_sig(bits):
    pad = padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                      salt_length=hashes.SHA256().digest_size)
    sha = hashes.SHA256()

    def keygen():
        return rsa.generate_private_key(PUBLIC_EXPONENT, bits)

    def sign(priv, msg):
        return priv.sign(msg, pad, sha)

    def verify(pub, sig, msg):
        pub.verify(sig, msg, pad, sha)

    return keygen, sign, verify, RSA_KEYGEN_RUNS


def ecdsa_sig(curve, hash_cls):
    algo = ec.ECDSA(hash_cls())

    def keygen():
        return ec.generate_private_key(curve)

    def sign(priv, msg):
        return priv.sign(msg, algo)

    def verify(pub, sig, msg):
        pub.verify(sig, msg, algo)

    return keygen, sign, verify, RUNS


def ed25519_sig():
    def keygen():
        return ed25519.Ed25519PrivateKey.generate()

    def sign(priv, msg):
        return priv.sign(msg)

    def verify(pub, sig, msg):
        pub.verify(sig, msg)

    return keygen, sign, verify, RUNS


def mldsa_sig(private_cls):
    def keygen():
        return private_cls.generate()

    def sign(priv, msg):
        return priv.sign(msg)

    def verify(pub, sig, msg):
        pub.verify(sig, msg)

    return keygen, sign, verify, RUNS


def signature_algorithms():
    return [
        ("RSA-PSS-3072", rsa_pss_sig(3072)),
        ("RSA-PSS-7680", rsa_pss_sig(7680)),
        ("ECDSA-P-256", ecdsa_sig(ec.SECP256R1(), hashes.SHA256)),
        ("ECDSA-P-384", ecdsa_sig(ec.SECP384R1(), hashes.SHA384)),
        ("ECDSA-P-521", ecdsa_sig(ec.SECP521R1(), hashes.SHA512)),
        ("Ed25519", ed25519_sig()),
        ("ML-DSA-44", mldsa_sig(mldsa.MLDSA44PrivateKey)),
        ("ML-DSA-65", mldsa_sig(mldsa.MLDSA65PrivateKey)),
        ("ML-DSA-87", mldsa_sig(mldsa.MLDSA87PrivateKey)),
    ]


def bench_signatures(rec):
    print("Digital signatures", flush=True)
    message = os.urandom(SIGN_MESSAGE_BYTES)   # one message for everything
    for name, (keygen, sign, verify, keygen_runs) in signature_algorithms():
        rec.record("signature", name, "keygen", 0,
                   time_runs(keygen, keygen_runs))

        priv = keygen()
        pub = priv.public_key()
        signature = sign(priv, message)
        verify(pub, signature, message)        # raises if it does not verify

        rec.record("signature", name, "sign", 0,
                   time_runs(lambda: sign(priv, message), RUNS))
        rec.record("signature", name, "verify", 0,
                   time_runs(lambda: verify(pub, signature, message), RUNS))


# Part 3: authenticated encryption
def aead_algorithms():
    # (name, class, key length in bytes)
    return [
        ("AES-128-GCM", AESGCM, 16),
        ("AES-256-GCM", AESGCM, 32),
        ("ChaCha20-Poly1305", ChaCha20Poly1305, 32),
        ("AES-256-GCM-SIV", AESGCMSIV, 32),
    ]


def bench_aead(rec):
    print("Authenticated encryption", flush=True)
    new_nonce = lambda: os.urandom(NONCE_BYTES)   
    for name, cls, key_len in aead_algorithms():
        for length in AEAD_LENGTHS:
            key = os.urandom(key_len)
            message = os.urandom(length)
            aead = cls(key)

            # One ciphertext, outside the timing, for decrypt
            nonce = new_nonce()
            ciphertext = aead.encrypt(nonce, message, None)
            assert aead.decrypt(nonce, ciphertext, None) == message

            # A fresh random nonce each run, before the clock starts
            rec.record("aead", name, "encrypt", length,
                       time_runs(lambda n: aead.encrypt(n, message, None),
                                 RUNS, prepare=new_nonce))
            rec.record("aead", name, "decrypt", length,
                       time_runs(lambda: aead.decrypt(nonce, ciphertext, None),
                                 RUNS))


# Main
def openssl_version():
    try:
        from cryptography.hazmat.bindings._rust import openssl as rust_ossl
        return rust_ossl.OPENSSL_VERSION_TEXT  
    except Exception:
        pass
    try:
        from cryptography.hazmat.backends.openssl.backend import backend
        return backend.openssl_version_text()
    except Exception:
        return "unknown"


def print_environment():
    print("Environment")
    print(f"  platform:      {platform.platform()}")
    print(f"  machine:       {platform.machine()}")
    print(f"  processor:     {platform.processor() or 'unknown'}")
    print(f"  logical CPUs:  {os.cpu_count()}")
    print(f"  python:        {platform.python_version()}")
    print(f"  cryptography:  {cryptography.__version__}")
    print(f"  OpenSSL:       {openssl_version()}", flush=True)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python my_project.py <output_directory>")
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)

    print_environment()
    rec = Recorder(os.path.join(out_dir, "raw.csv"))
    try:
        bench_kems(rec)
        bench_signatures(rec)
        bench_aead(rec)
    finally:
        rec.close()
    print(f"Done. Wrote {os.path.join(out_dir, 'raw.csv')}")


if __name__ == "__main__":
    main()
