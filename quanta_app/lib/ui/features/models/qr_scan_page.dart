import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:mobile_scanner/mobile_scanner.dart';

import '../../../domain/models/app_language.dart';
import '../../../domain/models/peer_pairing.dart';

/// Full-screen Swiss-Monochrome QR scanner for instant 1-scan Tarkh-to-Tarkh
/// pairing (scans both Wi-Fi `http://<ip>:<port>/#key=...` and Bluetooth
/// `tarkh://pair?...` QR codes shown on the server device).
class QrScanPage extends StatefulWidget {
  const QrScanPage({
    super.key,
    this.approvalMode = false,
  });

  /// When true, scans `tarkh://approve?id=...&code=...` QR codes shown on a
  /// PC browser or terminal and pops a [TarkhPairingApproval].
  final bool approvalMode;

  @override
  State<QrScanPage> createState() => _QrScanPageState();
}

class _QrScanPageState extends State<QrScanPage> {
  final MobileScannerController _controller = MobileScannerController(
    formats: const [BarcodeFormat.qrCode],
    detectionSpeed: DetectionSpeed.noDuplicates,
  );
  bool _handled = false;
  bool _torchOn = false;
  String? _hintError;

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _onDetect(BarcodeCapture capture) {
    if (_handled) return;
    for (final barcode in capture.barcodes) {
      final raw = barcode.rawValue?.trim();
      if (raw == null || raw.isEmpty) continue;
      if (widget.approvalMode) {
        final approval = TarkhPairingApproval.tryParse(raw);
        if (approval != null) {
          _handled = true;
          HapticFeedback.mediumImpact();
          Navigator.of(context).pop<TarkhPairingApproval>(approval);
          return;
        }
        if (mounted) {
          setState(() {
            _hintError = context.tr(
              'Not a Tarkh PC approval QR code',
              'Ce QR code n’est pas un QR d’appairage PC Tarkh',
            );
          });
        }
        continue;
      }
      final parsed = TarkhPeerPairing.tryParse(raw);
      if (parsed != null) {
        _handled = true;
        HapticFeedback.mediumImpact();
        Navigator.of(context).pop<TarkhPeerPairing>(parsed);
        return;
      }
      if (mounted) {
        setState(() {
          _hintError = context.tr(
            'Not a Tarkh pairing QR code',
            'Ce QR code n’est pas un lien Tarkh',
          );
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(
        fit: StackFit.expand,
        children: [
          MobileScanner(
            controller: _controller,
            onDetect: _onDetect,
            errorBuilder: (context, error) => Center(
              child: Padding(
                padding: const EdgeInsets.all(24),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    const Icon(
                      Icons.videocam_off_rounded,
                      color: Colors.white70,
                      size: 40,
                    ),
                    const SizedBox(height: 12),
                    Text(
                      context.tr(
                        'Camera unavailable (${error.errorCode.name}). Grant camera permission or paste the Tarkh link instead.',
                        'Caméra indisponible (${error.errorCode.name}). Autorisez la caméra ou collez le lien Tarkh.',
                      ),
                      textAlign: TextAlign.center,
                      style: const TextStyle(color: Colors.white),
                    ),
                    const SizedBox(height: 16),
                    FilledButton(
                      onPressed: () => Navigator.of(context).pop(),
                      child: Text(context.tr('Back', 'Retour')),
                    ),
                  ],
                ),
              ),
            ),
          ),

          // Minimal Swiss-Monochrome scan frame reticle
          Center(
            child: IgnorePointer(
              child: Container(
                width: 248,
                height: 248,
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(20),
                  border: Border.all(color: Colors.white, width: 2.5),
                ),
              ),
            ),
          ),

          // Top bar: close + torch + camera switch
          SafeArea(
            child: Align(
              alignment: Alignment.topCenter,
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                child: Row(
                  children: [
                    IconButton.filledTonal(
                      style: IconButton.styleFrom(
                        backgroundColor: Colors.black54,
                        foregroundColor: Colors.white,
                      ),
                      tooltip: context.tr('Close', 'Fermer'),
                      onPressed: () => Navigator.of(context).pop(),
                      icon: const Icon(Icons.close_rounded),
                    ),
                    const Spacer(),
                    IconButton.filledTonal(
                      style: IconButton.styleFrom(
                        backgroundColor: Colors.black54,
                        foregroundColor: Colors.white,
                      ),
                      tooltip: context.tr('Toggle flash', 'Lampe torche'),
                      onPressed: () async {
                        await _controller.toggleTorch();
                        if (mounted) setState(() => _torchOn = !_torchOn);
                      },
                      icon: Icon(
                        _torchOn
                            ? Icons.flash_on_rounded
                            : Icons.flash_off_rounded,
                      ),
                    ),
                    const SizedBox(width: 8),
                    IconButton.filledTonal(
                      style: IconButton.styleFrom(
                        backgroundColor: Colors.black54,
                        foregroundColor: Colors.white,
                      ),
                      tooltip: context.tr('Switch camera', 'Changer de caméra'),
                      onPressed: () => _controller.switchCamera(),
                      icon: const Icon(Icons.cameraswitch_rounded),
                    ),
                  ],
                ),
              ),
            ),
          ),

          // Bottom caption pill
          SafeArea(
            child: Align(
              alignment: Alignment.bottomCenter,
              child: Padding(
                padding: const EdgeInsets.fromLTRB(20, 0, 20, 28),
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 16,
                    vertical: 11,
                  ),
                  decoration: BoxDecoration(
                    color: Colors.black.withValues(alpha: 0.72),
                    borderRadius: BorderRadius.circular(14),
                    border: Border.all(
                      color: Colors.white.withValues(alpha: 0.18),
                    ),
                  ),
                  child: Text(
                    _hintError ??
                        (widget.approvalMode
                            ? context.tr(
                                'Point at the QR code shown in your PC browser or terminal',
                                'Visez le QR code affiché sur votre navigateur PC ou terminal',
                              )
                            : context.tr(
                                'Point at the QR code on the Tarkh server phone (USB-C or Bluetooth)',
                                'Visez le QR code affiché sur le téléphone serveur Tarkh (USB-C ou Bluetooth)',
                              )),
                    textAlign: TextAlign.center,
                    style: const TextStyle(
                      color: Colors.white,
                      fontSize: 13,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
