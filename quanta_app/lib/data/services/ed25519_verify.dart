import 'dart:typed_data';

/// Pure-Dart RFC 8032 Ed25519 signature verifier with built-in FIPS 180-4 SHA-512.
///
/// Zero external package or native FFI dependencies so offline mobile & desktop
/// builds verify signed Tarkh model catalogs identically across all platforms.
class Ed25519Verifier {
  const Ed25519Verifier._();

  static final BigInt _p = (BigInt.one << 255) - BigInt.from(19);
  static final BigInt _l =
      (BigInt.one << 252) +
      BigInt.parse('27742317777372353535851937790883648493');
  static final BigInt _d =
      ((-BigInt.from(121665)) * BigInt.from(121666).modInverse(_p)) % _p;
  static final BigInt _d2 = (BigInt.two * _d) % _p;
  static final BigInt _i = BigInt.two.modPow((_p - BigInt.one) >> 2, _p);
  static final BigInt _pMinus5Div8 = (_p - BigInt.from(5)) >> 3;

  static final _ExtPoint _basePoint = _initBasePoint();

  static _ExtPoint _initBasePoint() {
    final by = (BigInt.from(4) * BigInt.from(5).modInverse(_p)) % _p;
    final bx = BigInt.parse(
      '15112221349535400772501151409588531511454012693041857206046113283949847762202',
    );
    return _ExtPoint(bx, by, BigInt.one, (bx * by) % _p);
  }

  /// Decodes a lowercase/uppercase hex string into bytes, returning `null` on
  /// malformed input or odd length.
  static Uint8List? decodeHex(String hex) {
    final clean = hex.trim();
    if (clean.isEmpty || clean.length.isOdd) return null;
    final out = Uint8List(clean.length >> 1);
    for (var i = 0; i < out.length; i++) {
      final hi = _hexNibble(clean.codeUnitAt(i << 1));
      final lo = _hexNibble(clean.codeUnitAt((i << 1) + 1));
      if (hi < 0 || lo < 0) return null;
      out[i] = (hi << 4) | lo;
    }
    return out;
  }

  static int _hexNibble(int codeUnit) {
    if (codeUnit >= 0x30 && codeUnit <= 0x39) return codeUnit - 0x30;
    if (codeUnit >= 0x61 && codeUnit <= 0x66) return codeUnit - 0x61 + 10;
    if (codeUnit >= 0x41 && codeUnit <= 0x46) return codeUnit - 0x41 + 10;
    return -1;
  }

  /// Verifies an Ed25519 [signature] (64 bytes) over exact raw [message] bytes
  /// using a 32-byte raw [publicKey], per RFC 8032 §5.1.7.
  static bool verify({
    required Uint8List message,
    required Uint8List signature,
    required Uint8List publicKey,
  }) {
    if (signature.length != 64 || publicKey.length != 32) return false;

    final rBytes = Uint8List.sublistView(signature, 0, 32);
    final sBytes = Uint8List.sublistView(signature, 32, 64);

    // Reject non-canonical S >= L to prevent signature malleability.
    final s = _fromLittleEndian(sBytes);
    if (s >= _l) return false;

    final aPoint = _decodePoint(publicKey);
    if (aPoint == null) return false;

    final rPoint = _decodePoint(rBytes);
    if (rPoint == null) return false;

    final hInput = Uint8List(64 + message.length);
    hInput.setRange(0, 32, rBytes);
    hInput.setRange(32, 64, publicKey);
    hInput.setRange(64, hInput.length, message);
    final hDigest = sha512(hInput);
    final k = _fromLittleEndian(hDigest) % _l;

    final lhs = _scalarMul(s, _basePoint);
    final rhs = _pointAdd(rPoint, _scalarMul(k, aPoint));
    return _pointEquals(lhs, rhs);
  }

  /// Convenience wrapper accepting hex-encoded [signatureHex] and [publicKeyHex].
  static bool verifyHex({
    required Uint8List message,
    required String signatureHex,
    required String publicKeyHex,
  }) {
    final sig = decodeHex(signatureHex);
    final pub = decodeHex(publicKeyHex);
    if (sig == null || pub == null) return false;
    return verify(message: message, signature: sig, publicKey: pub);
  }

  static BigInt _fromLittleEndian(Uint8List bytes) {
    var acc = BigInt.zero;
    for (var i = bytes.length - 1; i >= 0; i--) {
      acc = (acc << 8) | BigInt.from(bytes[i]);
    }
    return acc;
  }

  static _ExtPoint? _decodePoint(Uint8List bytes) {
    if (bytes.length != 32) return null;
    final sign = (bytes[31] >> 7) & 1;
    final yCopy = Uint8List.fromList(bytes);
    yCopy[31] &= 0x7F;
    final y = _fromLittleEndian(yCopy);
    if (y >= _p) return null;

    final y2 = (y * y) % _p;
    final u = (y2 - BigInt.one) % _p;
    final v = (_d * y2 + BigInt.one) % _p;
    final v3 = (((v * v) % _p) * v) % _p;
    final v7 = (((v3 * v3) % _p) * v) % _p;

    var x = (((u * v3) % _p) * ((u * v7) % _p).modPow(_pMinus5Div8, _p)) % _p;
    final vx2 = (v * ((x * x) % _p)) % _p;
    if (vx2 != u) {
      if (vx2 == (-u) % _p) {
        x = (x * _i) % _p;
      } else {
        return null;
      }
    }
    if (x == BigInt.zero && sign == 1) return null;
    if ((x.isOdd ? 1 : 0) != sign) {
      x = (_p - x) % _p;
    }
    return _ExtPoint(x, y, BigInt.one, (x * y) % _p);
  }

  static _ExtPoint _pointAdd(_ExtPoint p1, _ExtPoint p2) {
    final a = ((p1.y - p1.x) * (p2.y - p2.x)) % _p;
    final b = ((p1.y + p1.x) * (p2.y + p2.x)) % _p;
    final c = (((p1.t * _d2) % _p) * p2.t) % _p;
    final d = ((BigInt.two * p1.z) * p2.z) % _p;
    final e = (b - a) % _p;
    final f = (d - c) % _p;
    final g = (d + c) % _p;
    final h = (b + a) % _p;
    return _ExtPoint((e * f) % _p, (g * h) % _p, (f * g) % _p, (e * h) % _p);
  }

  static _ExtPoint _scalarMul(BigInt scalar, _ExtPoint point) {
    var r = _ExtPoint(BigInt.zero, BigInt.one, BigInt.one, BigInt.zero);
    var q = point;
    var k = scalar;
    while (k > BigInt.zero) {
      if (k.isOdd) {
        r = _pointAdd(r, q);
      }
      q = _pointAdd(q, q);
      k >>= 1;
    }
    return r;
  }

  static bool _pointEquals(_ExtPoint p1, _ExtPoint p2) {
    if (((p1.x * p2.z) - (p2.x * p1.z)) % _p != BigInt.zero) return false;
    if (((p1.y * p2.z) - (p2.y * p1.z)) % _p != BigInt.zero) return false;
    return true;
  }

  // ── Pure-Dart FIPS 180-4 SHA-512 (32-bit hi/lo pairs, VM + Web safe) ──────

  static const List<int> _sha512InitHi = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ];
  static const List<int> _sha512InitLo = [
    0xf3bcc908, 0x84caa73b, 0xfe94f82b, 0x5f1d36f1,
    0xade682d1, 0x2b3e6c1f, 0xfb41bd6b, 0x137e2179,
  ];

  static const List<int> _kHi = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    0xca273ece, 0xd186b8c7, 0xeada7dd6, 0xf57d4f7f, 0x06f067aa, 0x0a637dc5, 0x113f9804, 0x1b710b35,
    0x28db77f5, 0x32caab7b, 0x3c9ebe0a, 0x431d67c4, 0x4cc5d4be, 0x597f299c, 0x5fcb6fab, 0x6c44198c,
  ];
  static const List<int> _kLo = [
    0xd728ae22, 0x23ef65cd, 0xec4d3b2f, 0x8189dbbc, 0xf348b538, 0xb605d019, 0xaf194f9b, 0xda6d8118,
    0xa3030242, 0x45706fbe, 0x4ee4b28c, 0xd5ffb4e2, 0xf27b896f, 0x3b1696b1, 0x25c71235, 0xcf692694,
    0x9ef14ad2, 0x384f25e3, 0x8b8cd5b5, 0x77ac9c65, 0x592b0275, 0x6ea6e483, 0xbd41fbd4, 0x831153b5,
    0xee66dfab, 0x2db43210, 0x98fb213f, 0xbeef0ee4, 0x3da88fc2, 0x930aa725, 0xe003826f, 0x0a0e6e70,
    0x46d22ffc, 0x5c26c926, 0x5ac42aed, 0x9d95b3df, 0x8baf63de, 0x3c77b2a8, 0x47edaee6, 0x1482353b,
    0x4cf10364, 0xbc423001, 0xd0f89791, 0x0654be30, 0xd6ef5218, 0x5565a910, 0x5771202a, 0x32bbd1b8,
    0xb8d2d0c8, 0x5141ab53, 0xdf8eeb99, 0xe19b48a8, 0xc5c95a63, 0xe3418acb, 0x7763e373, 0xd6b2b8a3,
    0x5defb2fc, 0x43172f60, 0xa1f0ab72, 0x1a6439ec, 0x23631e28, 0xde82bde9, 0xb2c67915, 0xe372532b,
    0xea26619c, 0x21c0c207, 0xcde0eb1e, 0xee6ed178, 0x72176fba, 0xa2c898a6, 0xbef90dae, 0x131c471b,
    0x23047d84, 0x40c72493, 0x15c9bebc, 0x9c100d4c, 0xcb3e42b6, 0xfc657e2a, 0x3ad6faec, 0x4a475817,
  ];

  /// Computes a standard 64-byte FIPS 180-4 SHA-512 digest.
  static Uint8List sha512(Uint8List data) {
    final len = data.length;
    final rem = (len + 17) % 128;
    final paddedLen = len + 17 + (rem == 0 ? 0 : (128 - rem));
    final buf = Uint8List(paddedLen);
    buf.setRange(0, len, data);
    buf[len] = 0x80;

    // 128-bit big-endian bit length (upper 64 bits are 0 for lengths < 2^61 bytes).
    final bitLenBig = BigInt.from(len) << 3;
    for (var i = 0; i < 8; i++) {
      buf[paddedLen - 1 - i] = ((bitLenBig >> (8 * i)) & BigInt.from(0xFF)).toInt();
    }

    final hHi = Uint32List.fromList(_sha512InitHi);
    final hLo = Uint32List.fromList(_sha512InitLo);
    final wHi = Uint32List(80);
    final wLo = Uint32List(80);

    for (var off = 0; off < paddedLen; off += 128) {
      for (var i = 0; i < 16; i++) {
        final j = off + i * 8;
        wHi[i] = ((buf[j] << 24) | (buf[j + 1] << 16) | (buf[j + 2] << 8) | buf[j + 3]) & 0xFFFFFFFF;
        wLo[i] = ((buf[j + 4] << 24) | (buf[j + 5] << 16) | (buf[j + 6] << 8) | buf[j + 7]) & 0xFFFFFFFF;
      }
      for (var i = 16; i < 80; i++) {
        final xHi = wHi[i - 15];
        final xLo = wLo[i - 15];
        final s0Hi = _rotrHi(xHi, xLo, 1) ^ _rotrHi(xHi, xLo, 8) ^ (xHi >>> 7);
        final s0Lo = _rotrLo(xHi, xLo, 1) ^ _rotrLo(xHi, xLo, 8) ^ ((xLo >>> 7) | ((xHi << 25) & 0xFFFFFFFF));

        final yHi = wHi[i - 2];
        final yLo = wLo[i - 2];
        final s1Hi = _rotrHi(yHi, yLo, 19) ^ _rotrHi(yHi, yLo, 61) ^ (yHi >>> 6);
        final s1Lo = _rotrLo(yHi, yLo, 19) ^ _rotrLo(yHi, yLo, 61) ^ ((yLo >>> 6) | ((yHi << 26) & 0xFFFFFFFF));

        final sumLo = wLo[i - 16] + s0Lo + wLo[i - 7] + s1Lo;
        final carry = sumLo ~/ 0x100000000;
        wLo[i] = sumLo & 0xFFFFFFFF;
        wHi[i] = (wHi[i - 16] + s0Hi + wHi[i - 7] + s1Hi + carry) & 0xFFFFFFFF;
      }

      var aHi = hHi[0], aLo = hLo[0];
      var bHi = hHi[1], bLo = hLo[1];
      var cHi = hHi[2], cLo = hLo[2];
      var dHi = hHi[3], dLo = hLo[3];
      var eHi = hHi[4], eLo = hLo[4];
      var fHi = hHi[5], fLo = hLo[5];
      var gHi = hHi[6], gLo = hLo[6];
      var hhHi = hHi[7], hhLo = hLo[7];

      for (var i = 0; i < 80; i++) {
        final s1Hi = _rotrHi(eHi, eLo, 14) ^ _rotrHi(eHi, eLo, 18) ^ _rotrHi(eHi, eLo, 41);
        final s1Lo = _rotrLo(eHi, eLo, 14) ^ _rotrLo(eHi, eLo, 18) ^ _rotrLo(eHi, eLo, 41);
        final chHi = (eHi & fHi) ^ ((~eHi & 0xFFFFFFFF) & gHi);
        final chLo = (eLo & fLo) ^ ((~eLo & 0xFFFFFFFF) & gLo);

        final t1LoSum = hhLo + s1Lo + chLo + _kLo[i] + wLo[i];
        final t1Carry = t1LoSum ~/ 0x100000000;
        final t1Lo = t1LoSum & 0xFFFFFFFF;
        final t1Hi = (hhHi + s1Hi + chHi + _kHi[i] + wHi[i] + t1Carry) & 0xFFFFFFFF;

        final s0Hi = _rotrHi(aHi, aLo, 28) ^ _rotrHi(aHi, aLo, 34) ^ _rotrHi(aHi, aLo, 39);
        final s0Lo = _rotrLo(aHi, aLo, 28) ^ _rotrLo(aHi, aLo, 34) ^ _rotrLo(aHi, aLo, 39);
        final majHi = (aHi & bHi) ^ (aHi & cHi) ^ (bHi & cHi);
        final majLo = (aLo & bLo) ^ (aLo & cLo) ^ (bLo & cLo);

        final t2LoSum = s0Lo + majLo;
        final t2Carry = t2LoSum ~/ 0x100000000;
        final t2Lo = t2LoSum & 0xFFFFFFFF;
        final t2Hi = (s0Hi + majHi + t2Carry) & 0xFFFFFFFF;

        hhHi = gHi; hhLo = gLo;
        gHi = fHi; gLo = fLo;
        fHi = eHi; fLo = eLo;

        final eLoSum = dLo + t1Lo;
        eLo = eLoSum & 0xFFFFFFFF;
        eHi = (dHi + t1Hi + (eLoSum ~/ 0x100000000)) & 0xFFFFFFFF;

        dHi = cHi; dLo = cLo;
        cHi = bHi; cLo = bLo;
        bHi = aHi; bLo = aLo;

        final aLoSum = t1Lo + t2Lo;
        aLo = aLoSum & 0xFFFFFFFF;
        aHi = (t1Hi + t2Hi + (aLoSum ~/ 0x100000000)) & 0xFFFFFFFF;
      }

      void addH(int idx, int hi, int lo) {
        final sumLo = hLo[idx] + lo;
        hLo[idx] = sumLo & 0xFFFFFFFF;
        hHi[idx] = (hHi[idx] + hi + (sumLo ~/ 0x100000000)) & 0xFFFFFFFF;
      }

      addH(0, aHi, aLo);
      addH(1, bHi, bLo);
      addH(2, cHi, cLo);
      addH(3, dHi, dLo);
      addH(4, eHi, eLo);
      addH(5, fHi, fLo);
      addH(6, gHi, gLo);
      addH(7, hhHi, hhLo);
    }

    final out = Uint8List(64);
    for (var i = 0; i < 8; i++) {
      final hi = hHi[i];
      final lo = hLo[i];
      out[i * 8] = (hi >>> 24) & 0xFF;
      out[i * 8 + 1] = (hi >>> 16) & 0xFF;
      out[i * 8 + 2] = (hi >>> 8) & 0xFF;
      out[i * 8 + 3] = hi & 0xFF;
      out[i * 8 + 4] = (lo >>> 24) & 0xFF;
      out[i * 8 + 5] = (lo >>> 16) & 0xFF;
      out[i * 8 + 6] = (lo >>> 8) & 0xFF;
      out[i * 8 + 7] = lo & 0xFF;
    }
    return out;
  }

  static int _rotrHi(int hi, int lo, int n) {
    if (n < 32) {
      return ((hi >>> n) | ((lo << (32 - n)) & 0xFFFFFFFF)) & 0xFFFFFFFF;
    }
    final m = n - 32;
    return ((lo >>> m) | ((hi << (32 - m)) & 0xFFFFFFFF)) & 0xFFFFFFFF;
  }

  static int _rotrLo(int hi, int lo, int n) {
    if (n < 32) {
      return ((lo >>> n) | ((hi << (32 - n)) & 0xFFFFFFFF)) & 0xFFFFFFFF;
    }
    final m = n - 32;
    return ((hi >>> m) | ((lo << (32 - m)) & 0xFFFFFFFF)) & 0xFFFFFFFF;
  }
}

class _ExtPoint {
  const _ExtPoint(this.x, this.y, this.z, this.t);
  final BigInt x;
  final BigInt y;
  final BigInt z;
  final BigInt t;
}
