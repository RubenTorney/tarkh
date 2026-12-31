import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

enum VoiceAvatarStyle {
  spectralOrb,
  gyroRings,
  fluidPersona;

  static VoiceAvatarStyle fromName(String? name) =>
      VoiceAvatarStyle.values.firstWhere(
        (e) => e.name == name,
        orElse: () => VoiceAvatarStyle.spectralOrb,
      );
}

enum VoiceCallPhase {
  idle,
  listening,
  thinking,
  speaking,
  muted,
}

/// Pure-Canvas 60 fps **Tarkh Dot (Concept B)** Swiss industrial companion mascot:
/// - Sculpted soft trapezoid-squircle ceramic/graphite head with signature
///   integrated top-right ear-fin (emerald-mint acoustic edge glow when listening)
///   and a chunky rounded pill pedestal base featuring 3 animated status LED dots.
/// - Recessed piano-black glass visor hosting a crisp warm amber-ivory micro-LED
///   matrix face with rosy coral cheek blush (`••`) and zero element overlap:
///   - `idle`: twin 4x4 dot-matrix eyes with natural blinks + cute 5-dot smile.
///   - `listening`: attentive wide 4x4 eyes + emerald ear-fin glow + subtle acoustic ripple.
///   - `thinking`: focused angled dot brows + pondering eyes + chasing base dots.
///   - `speaking`: joyful curved `^ ^` dot-arc eyes + live 7-column RMS LED equalizer mouth.
///   - `muted`: calm resting closed-eye dot arcs.
/// - Automatic eye-tracking glances warmly up-right toward any staged PiP photo (`isSeeing`),
///   and compact badge mode (`size <= 72`) zooms cleanly onto the head with a punchy 3x3
///   dot grid so the mascot stays razor-sharp inside the 56 dp Live Camera pill.
class SpectralAvatar3D extends StatefulWidget {
  const SpectralAvatar3D({
    super.key,
    required this.style,
    required this.phase,
    required this.level,
    this.size = 240,
    this.isSeeing = false,
    this.onTap,
  });

  final VoiceAvatarStyle style;
  final VoiceCallPhase phase;
  final double level; // 0.0 .. 1.0 audio energy
  final double size;
  final bool isSeeing;
  final VoidCallback? onTap;

  @override
  State<SpectralAvatar3D> createState() => _SpectralAvatar3DState();
}

class _SpectralAvatar3DState extends State<SpectralAvatar3D>
    with SingleTickerProviderStateMixin {
  late final AnimationController _ctrl;
  double _smoothLevel = 0.0;
  double _time = 0.0;
  int _lastTickUs = 0;

  double _idleAmt = 1.0;
  double _listenAmt = 0.0;
  double _talkAmt = 0.0;
  double _thinkAmt = 0.0;
  double _muteAmt = 0.0;
  double _lensAmt = 0.0;

  double _headTiltSmooth = 0.0;
  double _forwardScaleSmooth = 1.0;
  double _nodOffsetSmooth = 0.0;
  double _ripplePhase = 0.0;
  double _eyePulseSmooth = 0.0;

  Color _accent = const Color(0xFFF5D6A7);

  double _hopTimer = 0.0;
  VoiceCallPhase _prevPhase = VoiceCallPhase.idle;

  // Natural blink scheduler
  double _nextBlinkAt = 2.6;
  double _blinkStart = -10.0;
  bool _doubleBlink = false;

  // Smooth expressive gaze (glances up-right at staged PiP photo when isSeeing)
  double _gazeX = 0.0;
  double _gazeY = 0.0;

  // Rolling speech envelope history for the 7-column LED voice equalizer
  final List<double> _talkHistory = List<double>.filled(16, 0.0);
  int _talkHistHead = 0;
  double _histAccum = 0.0;

  @override
  void initState() {
    super.initState();
    _prevPhase = widget.phase;
    _idleAmt = widget.phase == VoiceCallPhase.idle ? 1.0 : 0.0;
    _listenAmt = widget.phase == VoiceCallPhase.listening ? 1.0 : 0.0;
    _talkAmt = widget.phase == VoiceCallPhase.speaking ? 1.0 : 0.0;
    _thinkAmt = widget.phase == VoiceCallPhase.thinking ? 1.0 : 0.0;
    _muteAmt = widget.phase == VoiceCallPhase.muted ? 1.0 : 0.0;
    _accent = _targetAccentFor(widget.phase);
    _hopTimer = 0.42;
    _ctrl = AnimationController(
      vsync: this,
      duration: const Duration(seconds: 60),
    )
      ..addListener(_onTick)
      ..repeat();
  }

  @override
  void didUpdateWidget(covariant SpectralAvatar3D oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.phase != _prevPhase) {
      if ((_prevPhase == VoiceCallPhase.speaking &&
              widget.phase == VoiceCallPhase.listening) ||
          (_prevPhase == VoiceCallPhase.muted &&
              widget.phase != VoiceCallPhase.muted)) {
        _hopTimer = 0.42;
      }
      _prevPhase = widget.phase;
    }
  }

  Color _targetAccentFor(VoiceCallPhase phase) => switch (phase) {
        VoiceCallPhase.listening => const Color(0xFF34D399), // Calm Emerald-Mint
        VoiceCallPhase.thinking => const Color(0xFFFBBF24), // Warm Studio Amber
        VoiceCallPhase.speaking => const Color(0xFFFDBA74), // Warm Ivory-Amber
        VoiceCallPhase.muted => const Color(0xFF64748B), // Calm Slate
        VoiceCallPhase.idle => const Color(0xFFF5D6A7), // Warm Ceramic Ivory
      };

  void _onTick() {
    final nowUs = DateTime.now().microsecondsSinceEpoch;
    final dt = _lastTickUs == 0
        ? (1.0 / 60.0)
        : ((nowUs - _lastTickUs) / 1000000.0).clamp(0.001, 0.05);
    _lastTickUs = nowUs;
    _time += dt;

    if (_hopTimer > 0.0) _hopTimer = math.max(0.0, _hopTimer - dt);

    var target = widget.level.clamp(0.0, 1.0);
    if (widget.phase == VoiceCallPhase.speaking && target < 0.22) {
      target = 0.30 +
          0.44 *
              (0.5 + 0.5 * math.sin(_time * 8.4)) *
              (0.55 + 0.45 * math.sin(_time * 3.7 + 1.1));
    } else if (widget.phase == VoiceCallPhase.listening && target < 0.08) {
      target = 0.08 + 0.06 * (0.5 + 0.5 * math.sin(_time * 2.5));
    } else if (widget.phase == VoiceCallPhase.thinking) {
      target = 0.16 + 0.10 * (0.5 + 0.5 * math.sin(_time * 3.6));
    } else if (widget.phase == VoiceCallPhase.muted) {
      target = 0.0;
    }
    final lerpRate = target > _smoothLevel ? 16.0 : 7.0;
    _smoothLevel += (target - _smoothLevel) * (dt * lerpRate).clamp(0.0, 1.0);

    _histAccum += dt;
    if (_histAccum >= 0.032) {
      _histAccum = 0.0;
      _talkHistHead = (_talkHistHead + 1) % _talkHistory.length;
      _talkHistory[_talkHistHead] =
          widget.phase == VoiceCallPhase.speaking ? _smoothLevel : 0.0;
    }

    double blend(double cur, bool active, double rate) =>
        cur + ((active ? 1.0 : 0.0) - cur) * (dt * rate).clamp(0.0, 1.0);
    _idleAmt = blend(_idleAmt, widget.phase == VoiceCallPhase.idle, 5.5);
    _listenAmt = blend(_listenAmt, widget.phase == VoiceCallPhase.listening, 7.0);
    _talkAmt = blend(_talkAmt, widget.phase == VoiceCallPhase.speaking, 8.0);
    _thinkAmt = blend(_thinkAmt, widget.phase == VoiceCallPhase.thinking, 6.5);
    _muteAmt = blend(_muteAmt, widget.phase == VoiceCallPhase.muted, 6.0);
    _lensAmt = blend(
      _lensAmt,
      widget.isSeeing && widget.phase != VoiceCallPhase.muted,
      7.0,
    );

    _ripplePhase +=
        dt * (0.68 + _smoothLevel * 1.35 * _listenAmt + 0.30 * _talkAmt);

    final targetTilt = math.sin(_time * 0.95) * 0.020 +
        (0.095 + 0.030 * math.sin(_time * 1.35)) * _thinkAmt +
        (-0.045 + 0.030 * math.sin(_time * 1.95)) * _listenAmt +
        (0.042 * math.sin(_time * 2.25) * (0.55 + 0.45 * _smoothLevel)) *
            _talkAmt +
        (0.055 * _lensAmt);
    _headTiltSmooth +=
        (targetTilt - _headTiltSmooth) * (dt * 6.5).clamp(0.0, 1.0);

    final targetForward = 1.0 +
        0.012 * math.sin(_time * 1.65) * _idleAmt +
        (0.040 + 0.022 * _smoothLevel) * _listenAmt +
        0.020 * _smoothLevel * _talkAmt;
    _forwardScaleSmooth +=
        (targetForward - _forwardScaleSmooth) * (dt * 6.0).clamp(0.0, 1.0);

    final targetNod =
        math.sin(_time * 5.0) * (0.45 + 0.55 * _smoothLevel) * _talkAmt;
    _nodOffsetSmooth +=
        (targetNod - _nodOffsetSmooth) * (dt * 9.0).clamp(0.0, 1.0);

    final targetEyePulse = (_smoothLevel * _listenAmt * 1.10).clamp(0.0, 1.0);
    _eyePulseSmooth +=
        (targetEyePulse - _eyePulseSmooth) * (dt * 10.0).clamp(0.0, 1.0);

    final wantAccent = _targetAccentFor(widget.phase);
    _accent =
        Color.lerp(_accent, wantAccent, (dt * 4.5).clamp(0.0, 1.0)) ?? wantAccent;

    if (widget.phase != VoiceCallPhase.muted && _time >= _nextBlinkAt) {
      _blinkStart = _time;
      final hash = (math.sin(_time * 17.31) * 43758.5453).abs() % 1.0;
      _doubleBlink = !_doubleBlink && hash < 0.20;
      _nextBlinkAt = _time + (_doubleBlink ? 0.26 : (3.0 + hash * 3.4));
    }

    double wantGx = 0.0;
    double wantGy = 0.0;
    if (widget.phase == VoiceCallPhase.thinking) {
      wantGx = math.sin(_time * 1.15) * 0.65;
      wantGy = -0.45;
    } else if (widget.isSeeing && widget.phase != VoiceCallPhase.muted) {
      // Warm attentive glance up-right toward the staged PiP photo card
      wantGx = 0.68 + math.sin(_time * 1.15) * 0.14;
      wantGy = -0.44 + math.cos(_time * 0.90) * 0.10;
    } else if (widget.phase == VoiceCallPhase.idle) {
      wantGx = math.sin(_time * 0.55) * 0.34;
      wantGy = math.cos(_time * 0.42) * 0.14;
    } else if (widget.phase == VoiceCallPhase.listening) {
      wantGx = math.sin(_time * 0.90) * 0.22;
      wantGy = -0.06;
    }
    _gazeX += (wantGx - _gazeX) * (dt * 5.2).clamp(0.0, 1.0);
    _gazeY += (wantGy - _gazeY) * (dt * 5.2).clamp(0.0, 1.0);
  }

  void _handleTap() {
    _hopTimer = 0.44;
    widget.onTap?.call();
  }

  @override
  void dispose() {
    _ctrl.removeListener(_onTick);
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    final blinkElapsed = _time - _blinkStart;
    final isBlinking = blinkElapsed > 0.02 && blinkElapsed < 0.135;

    return GestureDetector(
      onTap: _handleTap,
      behavior: HitTestBehavior.opaque,
      child: SizedBox(
        width: widget.size,
        height: widget.size,
        child: AnimatedBuilder(
          animation: _ctrl,
          builder: (context, _) => CustomPaint(
            painter: _TarkhDotMascotPainter(
              phase: widget.phase,
              t: _time,
              energy: _smoothLevel,
              accent: _accent,
              idleAmt: _idleAmt,
              listenAmt: _listenAmt,
              talkAmt: _talkAmt,
              thinkAmt: _thinkAmt,
              muteAmt: _muteAmt,
              lensAmt: _lensAmt,
              headTiltSmooth: _headTiltSmooth,
              forwardScaleSmooth: _forwardScaleSmooth,
              nodOffsetSmooth: _nodOffsetSmooth,
              ripplePhase: _ripplePhase,
              eyePulseSmooth: _eyePulseSmooth,
              hopTimer: _hopTimer,
              isBlinking: isBlinking,
              gazeX: _gazeX,
              gazeY: _gazeY,
              talkHistory: _talkHistory,
              talkHistHead: _talkHistHead,
              isDark: isDark,
            ),
          ),
        ),
      ),
    );
  }
}

/// Real-time 60 fps multi-bar symmetrical frequency equalizer matching the
/// Tarkh Voice design. Smoothly animates with microphone RMS and TTS / PCM
/// playback amplitude across Light and Obsidian Dark themes.
class LiveAudioWaveform extends StatefulWidget {
  const LiveAudioWaveform({
    super.key,
    required this.phase,
    required this.level,
    this.height = 32,
    this.barCount = 41,
  });

  final VoiceCallPhase phase;
  final double level;
  final double height;
  final int barCount;

  @override
  State<LiveAudioWaveform> createState() => _LiveAudioWaveformState();
}

class _LiveAudioWaveformState extends State<LiveAudioWaveform>
    with SingleTickerProviderStateMixin {
  late final AnimationController _ctrl;
  double _smooth = 0.24;
  double _t = 0.0;
  int _lastUs = 0;

  @override
  void initState() {
    super.initState();
    _ctrl = AnimationController(
      vsync: this,
      duration: const Duration(seconds: 60),
    )
      ..addListener(_tick)
      ..repeat();
  }

  void _tick() {
    final nowUs = DateTime.now().microsecondsSinceEpoch;
    final dt = _lastUs == 0
        ? (1.0 / 60.0)
        : ((nowUs - _lastUs) / 1000000.0).clamp(0.001, 0.05);
    _lastUs = nowUs;

    final rate = switch (widget.phase) {
      VoiceCallPhase.speaking => 2.5,
      VoiceCallPhase.listening => 2.0,
      VoiceCallPhase.thinking => 1.7,
      VoiceCallPhase.idle => 1.05,
      VoiceCallPhase.muted => 0.25,
    };
    _t += dt * rate;

    var target = widget.level.clamp(0.0, 1.0);
    if (widget.phase == VoiceCallPhase.speaking && target < 0.34) {
      target = 0.42 +
          0.38 *
              (0.5 + 0.5 * math.sin(_t * 4.5)) *
              (0.55 + 0.45 * math.cos(_t * 2.3 + 0.8));
    } else if (widget.phase == VoiceCallPhase.listening && target < 0.24) {
      target = 0.26 + 0.16 * (0.5 + 0.5 * math.sin(_t * 2.2));
    } else if (widget.phase == VoiceCallPhase.thinking) {
      target = 0.26 + 0.14 * (0.5 + 0.5 * math.sin(_t * 3.0));
    } else if (widget.phase == VoiceCallPhase.idle) {
      target = 0.24 + 0.10 * (0.5 + 0.5 * math.sin(_t * 1.8));
    } else if (widget.phase == VoiceCallPhase.muted) {
      target = 0.0;
    }

    final lerp = target > _smooth ? 14.0 : 7.0;
    _smooth += (target - _smooth) * (dt * lerp).clamp(0.0, 1.0);
  }

  @override
  void dispose() {
    _ctrl.removeListener(_tick);
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    return SizedBox(
      height: widget.height,
      width: double.infinity,
      child: AnimatedBuilder(
        animation: _ctrl,
        builder: (context, _) => CustomPaint(
          painter: _WaveformPainter(
            t: _t,
            energy: _smooth,
            phase: widget.phase,
            barCount: widget.barCount,
            isDark: isDark,
          ),
        ),
      ),
    );
  }
}

class _WaveformPainter extends CustomPainter {
  const _WaveformPainter({
    required this.t,
    required this.energy,
    required this.phase,
    required this.barCount,
    required this.isDark,
  });

  final double t;
  final double energy;
  final VoiceCallPhase phase;
  final int barCount;
  final bool isDark;

  @override
  void paint(Canvas canvas, Size size) {
    final count = math.max(15, barCount);
    final step = size.width / count;
    final barW = math.min(2.6, step * 0.42).clamp(1.6, 2.8);
    final midY = size.height * 0.5;
    final maxHalfH = size.height * 0.46;

    final inactiveDot =
        isDark ? const Color(0xFF475160) : const Color(0xFF9BA6B6);
    final inkBar = isDark ? const Color(0xFFCBD5E1) : const Color(0xFF283241);
    final accentPrimary = switch (phase) {
      VoiceCallPhase.speaking =>
        isDark ? const Color(0xFFFED7AA) : const Color(0xFFEA580C),
      VoiceCallPhase.thinking =>
        isDark ? const Color(0xFFFDE68A) : const Color(0xFFD97706),
      _ => isDark ? const Color(0xFF34D399) : const Color(0xFF10B981),
    };
    final accentSecondary = switch (phase) {
      VoiceCallPhase.speaking =>
        isDark ? const Color(0xFFFCA5A5) : const Color(0xFFF97316),
      VoiceCallPhase.thinking =>
        isDark ? const Color(0xFFFBBF24) : const Color(0xFFB45309),
      _ => isDark ? const Color(0xFF6EE7B7) : const Color(0xFF059669),
    };

    final paint = Paint()
      ..style = PaintingStyle.fill
      ..isAntiAlias = true;

    for (var i = 0; i < count; i++) {
      final norm = (i / (count - 1)) * 2.0 - 1.0;
      final centerLobe =
          math.exp(-math.pow((norm - 0.06) * 2.5, 2).toDouble());
      final leftLobe =
          0.86 * math.exp(-math.pow((norm + 0.44) * 3.8, 2).toDouble());
      final rightLobe =
          0.74 * math.exp(-math.pow((norm - 0.50) * 4.0, 2).toDouble());
      final envelope = (centerLobe + leftLobe + rightLobe).clamp(0.0, 1.0);

      final wave1 = 0.5 + 0.5 * math.sin(i * 0.85 + t * 4.6);
      final wave2 = 0.5 + 0.5 * math.cos(i * 1.32 - t * 3.2);
      final harmonic = 0.38 + 0.62 * (wave1 * 0.62 + wave2 * 0.38);

      final activeScale =
          phase == VoiceCallPhase.muted ? 0.03 : (0.28 + energy * 0.72);
      final barHalfH = math.max(
        barW * 0.52,
        maxHalfH * envelope * harmonic * activeScale,
      );

      final x = (i + 0.5) * step;
      final isTall = barHalfH > barW * 1.2;
      final isAccentCluster = norm > -0.14 && norm < 0.58 && isTall;

      Color barColor;
      if (phase == VoiceCallPhase.muted || !isTall) {
        barColor = inactiveDot.withValues(alpha: isDark ? 0.58 : 0.68);
      } else if (isAccentCluster) {
        barColor = Color.lerp(
          accentPrimary,
          accentSecondary,
          harmonic,
        )!
            .withValues(alpha: isDark ? 0.92 : 0.88);
      } else {
        barColor = Color.lerp(
          inactiveDot,
          inkBar,
          (barHalfH / maxHalfH).clamp(0.35, 1.0),
        )!
            .withValues(alpha: isDark ? 0.86 : 0.84);
      }

      paint.color = barColor;
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromCenter(
            center: Offset(x, midY),
            width: barW,
            height: barHalfH * 2.0,
          ),
          Radius.circular(barW * 0.5),
        ),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _WaveformPainter old) =>
      old.t != t ||
      old.energy != energy ||
      old.phase != phase ||
      old.isDark != isDark;
}

/// Studio-faithful pure-Canvas renderer for **Concept B ("Tarkh Dot")**.
/// Zero heavy procedural grain or per-dot Gaussian blurs: crisp 60 fps across
/// Light (warm matte ceramic alabaster) and Dark (anodized obsidian graphite).
class _TarkhDotMascotPainter extends CustomPainter {
  const _TarkhDotMascotPainter({
    required this.phase,
    required this.t,
    required this.energy,
    required this.accent,
    required this.idleAmt,
    required this.listenAmt,
    required this.talkAmt,
    required this.thinkAmt,
    required this.muteAmt,
    required this.lensAmt,
    required this.headTiltSmooth,
    required this.forwardScaleSmooth,
    required this.nodOffsetSmooth,
    required this.ripplePhase,
    required this.eyePulseSmooth,
    required this.hopTimer,
    required this.isBlinking,
    required this.gazeX,
    required this.gazeY,
    required this.talkHistory,
    required this.talkHistHead,
    required this.isDark,
  });

  final VoiceCallPhase phase;
  final double t;
  final double energy;
  final Color accent;
  final double idleAmt;
  final double listenAmt;
  final double talkAmt;
  final double thinkAmt;
  final double muteAmt;
  final double lensAmt;
  final double headTiltSmooth;
  final double forwardScaleSmooth;
  final double nodOffsetSmooth;
  final double ripplePhase;
  final double eyePulseSmooth;
  final double hopTimer;
  final bool isBlinking;
  final double gazeX;
  final double gazeY;
  final List<double> talkHistory;
  final int talkHistHead;
  final bool isDark;

  // Warm ceramic ivory LED palette (Concept B signature)
  static const Color _ledCore = Color(0xFFFFF7E6);
  static const Color _ledWarm = Color(0xFFFAD7A0);
  static const Color _ledListenTint = Color(0xFF86EFAC);
  static const Color _ledBlush = Color(0xFFF48C84);
  static const Color _ledMuted = Color(0xFF7B8596);
  static const Color _emeraldGlow = Color(0xFF34D399);

  @override
  void paint(Canvas canvas, Size size) {
    final minSide = math.min(size.width, size.height);
    final isCompactBadge = minSide <= 74.0;
    final r = minSide * 0.5;
    final cx = size.width * 0.5;
    final cy = size.height * 0.5;

    final hopPhase = hopTimer > 0.0 ? (hopTimer / 0.44).clamp(0.0, 1.0) : 0.0;
    final hopY = -math.sin(hopPhase * math.pi) * r * 0.085;
    final breatheY = math.sin(t * 1.9) * r * (isCompactBadge ? 0.012 : 0.018);

    // 1. Subtle studio aura / listening acoustic ripple (kept strictly outside face)
    if (!isCompactBadge) {
      _paintAmbientHalo(canvas, cx, cy, r);
    }

    canvas.save();
    canvas.translate(cx, cy);
    canvas.scale(forwardScaleSmooth, forwardScaleSmooth);
    canvas.translate(-cx, -cy);

    if (isCompactBadge) {
      // Compact 56 dp Live Camera badge: zoom onto the sculpted head + ear-fin
      // so the 3x3 LED dot eyes and smile/EQ remain 100% readable over video.
      final headR = r * 1.04;
      final headCx = cx;
      final headCy = cy + r * 0.04 + breatheY + hopY * 0.4;
      canvas.save();
      canvas.translate(headCx, headCy);
      canvas.rotate(headTiltSmooth * 0.65);
      canvas.translate(-headCx, -headCy);
      _paintHeadShell(canvas, headCx, headCy, headR, compact: true);
      _paintVisorAndFace(canvas, headCx, headCy, headR, compact: true);
      canvas.restore();
    } else {
      // Full-body Concept B ("Tarkh Dot"): soft ground shadow + chunky pill base
      // with 3 status LED dots + sculpted trapezoid-squircle head with right ear-fin.
      final baseCy = cy + r * 0.535 + breatheY * 0.35 + hopY * 0.55;
      _paintGroundShadow(canvas, cx, cy + r * 0.775, r, hopPhase);
      _paintPedestalBase(canvas, cx, baseCy, r);

      final headCx = cx;
      final headCy = cy - r * 0.095 + breatheY + hopY + nodOffsetSmooth * r * 0.025;
      canvas.save();
      canvas.translate(headCx, headCy + r * 0.36);
      canvas.rotate(headTiltSmooth);
      canvas.translate(-headCx, -(headCy + r * 0.36));
      _paintHeadShell(canvas, headCx, headCy, r, compact: false);
      _paintVisorAndFace(canvas, headCx, headCy, r, compact: false);
      canvas.restore();
    }

    canvas.restore();
  }

  void _paintAmbientHalo(Canvas canvas, double cx, double cy, double r) {
    // Soft warm studio backlight behind the silhouette (never clashes with Swiss DA)
    final glowColor = listenAmt > 0.35
        ? _emeraldGlow
        : (talkAmt > 0.35
            ? const Color(0xFFF59E0B)
            : (isDark ? const Color(0xFFFDE68A) : const Color(0xFF94A3B8)));
    final glowAlpha = isDark
        ? (0.07 + 0.06 * listenAmt + 0.05 * energy)
        : (0.04 + 0.05 * listenAmt + 0.03 * energy);
    final haloRect = Rect.fromCircle(center: Offset(cx, cy - r * 0.04), radius: r * 0.96);
    canvas.drawCircle(
      Offset(cx, cy - r * 0.04),
      r * 0.96,
      Paint()
        ..shader = RadialGradient(
          colors: [
            glowColor.withValues(alpha: glowAlpha),
            glowColor.withValues(alpha: 0.0),
          ],
          stops: const [0.25, 1.0],
        ).createShader(haloRect),
    );

    // Gentle expanding acoustic ring ONLY when actively listening
    if (listenAmt > 0.08) {
      for (var k = 0; k < 2; k++) {
        final p = (ripplePhase * 0.55 + k * 0.5) % 1.0;
        final ringR = r * (0.66 + p * 0.30);
        final a = (1.0 - p) * (1.0 - p) * listenAmt * (0.20 + 0.22 * energy);
        canvas.drawCircle(
          Offset(cx, cy - r * 0.06),
          ringR,
          Paint()
            ..style = PaintingStyle.stroke
            ..strokeWidth = (1.4 - p * 0.6).clamp(0.6, 1.6)
            ..color = _emeraldGlow.withValues(alpha: a.clamp(0.0, 0.38)),
        );
      }
    }
  }

  void _paintGroundShadow(
    Canvas canvas,
    double cx,
    double sy,
    double r,
    double hopPhase,
  ) {
    final lift = math.sin(hopPhase * math.pi);
    final sw = r * (1.22 - lift * 0.14);
    final sh = r * (0.14 - lift * 0.025);
    final rect = Rect.fromCenter(center: Offset(cx, sy - r * 0.015), width: sw, height: sh);
    canvas.drawOval(
      rect,
      Paint()
        ..shader = RadialGradient(
          colors: [
            Colors.black.withValues(alpha: (isDark ? 0.48 : 0.14) * (1.0 - lift * 0.35)),
            Colors.black.withValues(alpha: (isDark ? 0.14 : 0.04) * (1.0 - lift * 0.35)),
            Colors.transparent,
          ],
          stops: const [0.0, 0.62, 1.0],
        ).createShader(rect),
    );
  }

  void _paintPedestalBase(Canvas canvas, double cx, double by, double r) {
    final bw = r * 0.98;
    final bh = r * 0.43;
    final rect = Rect.fromCenter(center: Offset(cx, by), width: bw, height: bh);
    final rrect = RRect.fromRectAndCorners(
      rect,
      topLeft: Radius.circular(r * 0.12),
      topRight: Radius.circular(r * 0.12),
      bottomLeft: Radius.circular(r * 0.21),
      bottomRight: Radius.circular(r * 0.21),
    );

    // 3D ceramic / matte anodized graphite body shading
    final bodyGrad = LinearGradient(
      begin: const Alignment(-0.75, -0.9),
      end: const Alignment(0.75, 1.0),
      colors: isDark
          ? const [Color(0xFF393D45), Color(0xFF23262C), Color(0xFF14161A)]
          : const [Color(0xFFF3EFE8), Color(0xFFE0D9CD), Color(0xFFC4BCAE)],
      stops: const [0.0, 0.55, 1.0],
    );
    canvas.drawRRect(rrect, Paint()..shader = bodyGrad.createShader(rect));

    // Soft cast shadow from the head overhanging the top of the pedestal
    canvas.save();
    canvas.clipRRect(rrect);
    final neckShadowRect = Rect.fromCenter(
      center: Offset(cx, rect.top + r * 0.015),
      width: bw * 0.92,
      height: bh * 0.40,
    );
    canvas.drawOval(
      neckShadowRect,
      Paint()
        ..shader = RadialGradient(
          colors: [
            Colors.black.withValues(alpha: isDark ? 0.55 : 0.22),
            Colors.transparent,
          ],
        ).createShader(neckShadowRect),
    );

    // Crisp Swiss industrial top-collar seam line (Dieter Rams / Concept B detail)
    final seamY = rect.top + bh * 0.26;
    canvas.drawLine(
      Offset(rect.left + r * 0.02, seamY),
      Offset(rect.right - r * 0.02, seamY),
      Paint()
        ..color = Colors.black.withValues(alpha: isDark ? 0.42 : 0.13)
        ..strokeWidth = (r * 0.012).clamp(0.8, 1.4),
    );
    canvas.drawLine(
      Offset(rect.left + r * 0.02, seamY + (r * 0.012).clamp(0.8, 1.4)),
      Offset(rect.right - r * 0.02, seamY + (r * 0.012).clamp(0.8, 1.4)),
      Paint()
        ..color = Colors.white.withValues(alpha: isDark ? 0.08 : 0.45)
        ..strokeWidth = (r * 0.009).clamp(0.6, 1.1),
    );
    canvas.restore();

    // Subtle outer hairline contour
    canvas.drawRRect(
      rrect,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = (r * 0.011).clamp(0.7, 1.2)
        ..color = isDark
            ? Colors.white.withValues(alpha: 0.11)
            : Colors.black.withValues(alpha: 0.08),
    );

    // 3 tiny horizontal status LED dots centered on the front of the base
    final dotY = by + bh * 0.11;
    final dotSpacing = r * 0.095;
    final dotR = (r * 0.021).clamp(1.4, 3.2);
    for (var i = 0; i < 3; i++) {
      final dx = cx + (i - 1) * dotSpacing;
      double intensity = 0.72 + 0.14 * math.sin(t * 2.1 + i * 0.6);
      Color c = _ledCore;
      if (muteAmt > 0.5) {
        c = _ledMuted;
        intensity = 0.35;
      } else if (thinkAmt > 0.4) {
        final wave = 0.5 + 0.5 * math.sin(t * 6.2 - i * 1.45);
        intensity = 0.30 + 0.70 * wave;
        c = Color.lerp(_ledWarm, _ledCore, wave)!;
      } else if (listenAmt > 0.4) {
        final wave = 0.5 + 0.5 * math.sin(t * 3.8 + i * 0.9);
        intensity = 0.55 + 0.45 * (wave * 0.5 + energy * 0.5);
        c = Color.lerp(_ledCore, _emeraldGlow, 0.55)!;
      } else if (talkAmt > 0.4) {
        final colE = i == 1 ? energy : energy * 0.75;
        intensity = 0.58 + 0.42 * colE;
        c = _ledCore;
      }
      _drawLedDot(canvas, Offset(dx, dotY), dotR, c, intensity, warmHalo: muteAmt < 0.5);
    }
  }

  /// Builds the iconic Concept B tapered trapezoid-squircle head with integrated
  /// stubby rounded right ear-fin seamlessly blended into the top-right shoulder.
  Path _buildHeadPath(double cx, double cy, double r) {
    final wBot = r * 1.32;
    final wTop = r * 1.06;
    final h = r * 0.95;
    final top = cy - h * 0.49;
    final bot = cy + h * 0.51;
    final hwTop = wTop * 0.5;
    final hwBot = wBot * 0.5;

    final p = Path();
    // Start at top-center crown
    p.moveTo(cx, top);
    // Sweep right toward the integrated stubby rounded ear-fin base
    p.cubicTo(
      cx + hwTop * 0.52,
      top,
      cx + hwTop * 0.66,
      top + h * 0.01,
      cx + hwTop * 0.72,
      top - h * 0.015,
    );
    // Smooth organic rise up the left side of the stubby right ear-fin
    p.cubicTo(
      cx + hwTop * 0.78,
      top - h * 0.14,
      cx + hwTop * 0.87,
      top - h * 0.195,
      cx + hwTop * 0.95,
      top - h * 0.185,
    );
    // Rounded tip and outer right drop of the ear-fin flowing into the right cheek
    p.cubicTo(
      cx + hwTop * 1.045,
      top - h * 0.175,
      cx + hwTop * 1.08,
      top - h * 0.02,
      cx + hwTop * 1.075,
      top + h * 0.16,
    );
    // Right cheek curve widening smoothly to plush bottom-right corner
    p.cubicTo(
      cx + hwBot * 1.01,
      cy + h * 0.02,
      cx + hwBot * 1.02,
      bot - h * 0.16,
      cx + hwBot * 0.82,
      bot - h * 0.03,
    );
    // Plush rounded bottom edge
    p.cubicTo(
      cx + hwBot * 0.62,
      bot + h * 0.025,
      cx - hwBot * 0.62,
      bot + h * 0.025,
      cx - hwBot * 0.82,
      bot - h * 0.03,
    );
    // Left cheek curve tapering gently up to top-left shoulder
    p.cubicTo(
      cx - hwBot * 1.02,
      bot - h * 0.16,
      cx - hwBot * 1.01,
      cy + h * 0.02,
      cx - hwTop * 1.04,
      top + h * 0.22,
    );
    // Top-left rounded shoulder back to crown center
    p.cubicTo(
      cx - hwTop * 1.00,
      top + h * 0.02,
      cx - hwTop * 0.62,
      top,
      cx,
      top,
    );
    p.close();
    return p;
  }

  /// Builds the recessed glossy visor screen matching the tapered head silhouette.
  Path _buildVisorPath(double cx, double cy, double r) {
    final wBot = r * 1.04;
    final wTop = r * 0.88;
    final h = r * 0.70;
    final vcy = cy + r * 0.025;
    final top = vcy - h * 0.5;
    final bot = vcy + h * 0.5;
    final hwTop = wTop * 0.5;
    final hwBot = wBot * 0.5;

    final p = Path();
    p.moveTo(cx, top);
    p.cubicTo(
      cx + hwTop * 0.66,
      top,
      cx + hwTop * 0.96,
      top + h * 0.04,
      cx + hwTop * 0.99,
      top + h * 0.26,
    );
    p.cubicTo(
      cx + hwBot * 1.01,
      vcy + h * 0.04,
      cx + hwBot * 1.01,
      bot - h * 0.18,
      cx + hwBot * 0.82,
      bot - h * 0.04,
    );
    p.cubicTo(
      cx + hwBot * 0.62,
      bot + h * 0.02,
      cx - hwBot * 0.62,
      bot + h * 0.02,
      cx - hwBot * 0.82,
      bot - h * 0.04,
    );
    p.cubicTo(
      cx - hwBot * 1.01,
      bot - h * 0.18,
      cx - hwBot * 1.01,
      vcy + h * 0.04,
      cx - hwTop * 0.99,
      top + h * 0.26,
    );
    p.cubicTo(
      cx - hwTop * 0.96,
      top + h * 0.04,
      cx - hwTop * 0.66,
      top,
      cx,
      top,
    );
    p.close();
    return p;
  }

  void _paintHeadShell(
    Canvas canvas,
    double cx,
    double cy,
    double r, {
    required bool compact,
  }) {
    final headPath = _buildHeadPath(cx, cy, r);
    final bounds = Rect.fromCenter(center: Offset(cx, cy), width: r * 1.45, height: r * 1.25);

    // Sculpted 3D studio keylight gradient (matte alabaster Light / anodized graphite Dark)
    final shellGrad = RadialGradient(
      center: const Alignment(-0.42, -0.58),
      radius: 1.18,
      colors: isDark
          ? const [Color(0xFF474C55), Color(0xFF2B2E35), Color(0xFF191B20), Color(0xFF121418)]
          : const [Color(0xFFFBF9F5), Color(0xFFECE7DF), Color(0xFFD6CFC3), Color(0xFFC0B8A9)],
      stops: const [0.0, 0.42, 0.82, 1.0],
    );
    canvas.drawPath(headPath, Paint()..shader = shellGrad.createShader(bounds));

    // Soft internal top-crown studio specular highlight + bottom bounce light
    canvas.save();
    canvas.clipPath(headPath);
    final specRect = Rect.fromCenter(
      center: Offset(cx - r * 0.16, cy - r * 0.39),
      width: r * 1.10,
      height: r * 0.42,
    );
    canvas.drawOval(
      specRect,
      Paint()
        ..shader = RadialGradient(
          colors: [
            Colors.white.withValues(alpha: isDark ? 0.11 : 0.28),
            Colors.transparent,
          ],
        ).createShader(specRect),
    );

    // Signature Concept B Listening Ear-Fin Glow (calm emerald-mint along the right ear-fin!)
    if (listenAmt > 0.06) {
      final earGlowCenter = Offset(cx + r * 0.50, cy - r * 0.52);
      final earGlowRect = Rect.fromCircle(center: earGlowCenter, radius: r * 0.34);
      canvas.drawCircle(
        earGlowCenter,
        r * 0.34,
        Paint()
          ..shader = RadialGradient(
            colors: [
              _emeraldGlow.withValues(alpha: (0.48 + 0.28 * energy) * listenAmt),
              _emeraldGlow.withValues(alpha: 0.0),
            ],
          ).createShader(earGlowRect),
      );
    }
    canvas.restore();

    // Crisp outer rim contour (switches softly to emerald-mint on active listening)
    final rimBase = isDark
        ? Colors.white.withValues(alpha: 0.14)
        : Colors.black.withValues(alpha: 0.08);
    final rimColor = listenAmt > 0.1
        ? Color.lerp(rimBase, _emeraldGlow.withValues(alpha: 0.55), listenAmt * 0.65)!
        : rimBase;
    canvas.drawPath(
      headPath,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = (r * (compact ? 0.024 : 0.013)).clamp(0.8, 1.5)
        ..color = rimColor,
    );
  }

  void _paintVisorAndFace(
    Canvas canvas,
    double cx,
    double cy,
    double r, {
    required bool compact,
  }) {
    final visorPath = _buildVisorPath(cx, cy, r);
    final vcy = cy + r * 0.025;
    final vw = r * 1.04;
    final vh = r * 0.70;
    final visorBounds = Rect.fromCenter(center: Offset(cx, vcy), width: vw, height: vh);

    // Outer recessed bezel ring for realistic 3D inset depth
    canvas.drawPath(
      visorPath,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = (r * 0.036).clamp(1.6, 4.2)
        ..color = isDark
            ? Colors.black.withValues(alpha: 0.62)
            : const Color(0xFF9C9486).withValues(alpha: 0.34),
    );

    // Deep glossy piano-black OLED glass screen
    final screenGrad = LinearGradient(
      begin: Alignment.topCenter,
      end: Alignment.bottomCenter,
      colors: const [Color(0xFF14161B), Color(0xFF060709), Color(0xFF0B0D11)],
      stops: const [0.0, 0.52, 1.0],
    );
    canvas.drawPath(visorPath, Paint()..shader = screenGrad.createShader(visorBounds));

    canvas.save();
    canvas.clipPath(visorPath);

    // Ultra-subtle curved OLED top-left glass reflection
    final sheenRect = Rect.fromCenter(
      center: Offset(cx - vw * 0.12, vcy - vh * 0.42),
      width: vw * 0.96,
      height: vh * 0.56,
    );
    canvas.drawOval(
      sheenRect,
      Paint()
        ..shader = LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [
            Colors.white.withValues(alpha: 0.09),
            Colors.white.withValues(alpha: 0.0),
          ],
        ).createShader(sheenRect),
    );

    // Subtle visor inner tint on listening / speaking
    if (listenAmt > 0.12) {
      canvas.drawCircle(
        Offset(cx, vcy),
        vw * 0.55,
        Paint()
          ..shader = RadialGradient(
            colors: [
              _emeraldGlow.withValues(alpha: 0.08 * listenAmt * (0.6 + 0.4 * energy)),
              Colors.transparent,
            ],
          ).createShader(visorBounds),
      );
    }

    // ---- LED MATRIX FACE (Concept B Signature Warm Amber-Ivory Matrix) ----
    final gx = gazeX * vw * 0.055;
    final gy = gazeY * vh * 0.065;
    final eyeY = vcy - vh * 0.085 + gy;
    final eyeDx = vw * 0.225;
    final mouthY = vcy + vh * 0.215 + gy * 0.45;
    final dotBaseR = (r * (compact ? 0.029 : 0.0185)).clamp(1.05, 3.6);

    final Color eyeColor = muteAmt > 0.5
        ? _ledMuted
        : (listenAmt > 0.45
            ? Color.lerp(_ledCore, _ledListenTint, 0.22 + 0.18 * eyePulseSmooth)!
            : _ledCore);

    // Rosy coral micro-blush (`••`) below outer corners of each eye
    if (!compact && muteAmt < 0.7) {
      final blushAlpha =
          (0.68 + 0.22 * talkAmt + 0.12 * listenAmt) * (1.0 - muteAmt);
      final blushY = vcy + vh * 0.165 + gy * 0.35;
      final blushDotR = dotBaseR * 0.88;
      final blushGap = dotBaseR * 2.5;
      for (final side in const [-1.0, 1.0]) {
        final bx = cx + side * vw * 0.335 + gx * 0.6;
        _drawLedDot(
          canvas,
          Offset(bx - blushGap * 0.5, blushY),
          blushDotR,
          _ledBlush,
          blushAlpha,
          warmHalo: true,
        );
        _drawLedDot(
          canvas,
          Offset(bx + blushGap * 0.5, blushY),
          blushDotR,
          _ledBlush,
          blushAlpha * 0.92,
          warmHalo: true,
        );
      }
    }

    // ---- EYES ----
    if (muteAmt > 0.55) {
      // Peaceful sleeping closed-eye downward dot-arcs (`◡ ◡`)
      for (final side in const [-1.0, 1.0]) {
        _paintDotArcEye(
          canvas,
          Offset(cx + side * eyeDx, eyeY + vh * 0.03),
          dotBaseR,
          _ledMuted,
          upward: false,
          intensity: 0.58,
          compact: compact,
        );
      }
    } else if (talkAmt > 0.52) {
      // Concept B Thumbnail 3: Joyful happy curved upward `^ ^` dot-arcs!
      final bounce = -energy * vh * 0.025;
      for (final side in const [-1.0, 1.0]) {
        _paintDotArcEye(
          canvas,
          Offset(cx + side * eyeDx + gx * 0.5, eyeY + bounce),
          dotBaseR * 1.06,
          _ledCore,
          upward: true,
          intensity: 0.96,
          compact: compact,
        );
      }
    } else if (thinkAmt > 0.52) {
      // Concept B Thumbnail 2: Focused tilted dot brows + compact glancing eyes!
      _paintThinkingMatrixEyes(
        canvas,
        cx,
        eyeY,
        eyeDx,
        gx,
        gy,
        dotBaseR,
        compact: compact,
      );
    } else {
      // Concept B Hero Idle & Listening: Iconic 4x4 (or 3x3 compact) rounded dot-matrix eyes!
      final gridN = compact ? 3 : 4;
      final pitch = dotBaseR * (compact ? 2.85 : 2.62);
      final eyeIntensity = (0.94 + 0.06 * eyePulseSmooth).clamp(0.0, 1.0);
      for (final side in const [-1.0, 1.0]) {
        final ecx = cx + side * eyeDx + gx;
        if (isBlinking) {
          // Crisp single horizontal blink row
          for (var c = 0; c < gridN; c++) {
            final ox = (c - (gridN - 1) * 0.5) * pitch;
            _drawLedDot(
              canvas,
              Offset(ecx + ox, eyeY + pitch * 0.35),
              dotBaseR * 0.95,
              eyeColor,
              eyeIntensity,
              warmHalo: true,
            );
          }
        } else {
          for (var row = 0; row < gridN; row++) {
            for (var col = 0; col < gridN; col++) {
              final isCorner = (row == 0 || row == gridN - 1) &&
                  (col == 0 || col == gridN - 1);
              final ox = (col - (gridN - 1) * 0.5) * pitch;
              final oy = (row - (gridN - 1) * 0.5) * pitch;
              // Soft corner dimming creates Concept B's plush rounded-square LED glow
              final cellAlpha = isCorner ? (eyeIntensity * 0.78) : eyeIntensity;
              final cellR = isCorner ? (dotBaseR * 0.90) : dotBaseR;
              _drawLedDot(
                canvas,
                Offset(ecx + ox, eyeY + oy),
                cellR,
                eyeColor,
                cellAlpha,
                warmHalo: true,
              );
            }
          }
        }
      }
    }

    // ---- MOUTH ----
    if (muteAmt > 0.55) {
      _drawLedDot(canvas, Offset(cx, mouthY), dotBaseR * 0.85, _ledMuted, 0.45, warmHalo: false);
    } else if (talkAmt > 0.45) {
      // Concept B Thumbnail 3: 7-column symmetric live micro-LED voice equalizer!
      _paintSpeakingLedEqualizer(
        canvas,
        cx,
        mouthY,
        dotBaseR,
        compact: compact,
      );
    } else if (thinkAmt > 0.52) {
      // Concept B Thumbnail 2: Cute small tilted 2-dot pondering mouth
      final step = dotBaseR * 2.55;
      _drawLedDot(canvas, Offset(cx - step * 0.55 + gx * 0.35, mouthY + dotBaseR * 0.4), dotBaseR * 0.92, _ledCore, 0.86, warmHalo: true);
      _drawLedDot(canvas, Offset(cx + step * 0.55 + gx * 0.35, mouthY - dotBaseR * 0.4), dotBaseR * 0.92, _ledCore, 0.86, warmHalo: true);
    } else {
      // Concept B Hero Idle & Listening: Cute curved 5-dot micro-smile (`◡`)
      final smilePts = compact
          ? const [
              Offset(-1.6, -0.45),
              Offset(0.0, 0.55),
              Offset(1.6, -0.45),
            ]
          : const [
              Offset(-2.25, -0.75),
              Offset(-1.15, 0.25),
              Offset(0.0, 0.62),
              Offset(1.15, 0.25),
              Offset(2.25, -0.75),
            ];
      final step = dotBaseR * 2.25;
      final openBoost = listenAmt * energy * dotBaseR * 0.9;
      for (var i = 0; i < smilePts.length; i++) {
        final pt = smilePts[i];
        final isMid = pt.dx == 0.0;
        _drawLedDot(
          canvas,
          Offset(
            cx + pt.dx * step + gx * 0.45,
            mouthY + pt.dy * step + (isMid ? openBoost : 0.0),
          ),
          dotBaseR * 0.94,
          eyeColor,
          0.95,
          warmHalo: true,
        );
      }
    }

    canvas.restore();

    // Subtle crisp inner glass rim
    canvas.drawPath(
      visorPath,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = (r * 0.011).clamp(0.7, 1.3)
        ..color = Colors.white.withValues(alpha: isDark ? 0.10 : 0.22),
    );
  }

  void _paintDotArcEye(
    Canvas canvas,
    Offset center,
    double dotR,
    Color color, {
    required bool upward,
    required double intensity,
    required bool compact,
  }) {
    final pts = compact
        ? const [
            Offset(-1.55, 0.65),
            Offset(0.0, -0.55),
            Offset(1.55, 0.65),
          ]
        : const [
            Offset(-2.25, 0.90),
            Offset(-1.15, -0.15),
            Offset(0.0, -0.60),
            Offset(1.15, -0.15),
            Offset(2.25, 0.90),
          ];
    final step = dotR * 2.25;
    final flip = upward ? 1.0 : -1.0;
    for (final pt in pts) {
      _drawLedDot(
        canvas,
        Offset(center.dx + pt.dx * step, center.dy + pt.dy * step * flip),
        dotR,
        color,
        intensity,
        warmHalo: intensity > 0.7,
      );
    }
  }

  void _paintThinkingMatrixEyes(
    Canvas canvas,
    double cx,
    double eyeY,
    double eyeDx,
    double gx,
    double gy,
    double dotR, {
    required bool compact,
  }) {
    final pitch = dotR * (compact ? 2.65 : 2.45);
    final pulse = 0.85 + 0.15 * math.sin(t * 4.2);
    for (final side in const [-1.0, 1.0]) {
      final ecx = cx + side * eyeDx + gx * 0.85;
      // Symmetric focused thinking brows (`\` on left eye, `/` on right eye — Concept B Thumbnail 2)
      final browPts = compact
          ? const [Offset(-1.0, -1.45), Offset(0.0, -1.15), Offset(1.0, -0.85)]
          : const [
              Offset(-1.4, -1.55),
              Offset(-0.45, -1.30),
              Offset(0.45, -1.05),
              Offset(1.4, -0.80),
            ];
      for (final bp in browPts) {
        // Mirror horizontally across center: outer edge higher, inner edge gently angled down
        final bx = ecx - side * bp.dx * pitch;
        _drawLedDot(
          canvas,
          Offset(bx, eyeY + bp.dy * pitch),
          dotR * 0.90,
          _ledWarm,
          0.90 * pulse,
          warmHalo: true,
        );
      }
      // Compact 3x2 concentrated dot pupil underneath
      for (var row = 0; row < 2; row++) {
        for (var col = 0; col < (compact ? 2 : 3); col++) {
          final ox = (col - (compact ? 0.5 : 1.0)) * pitch;
          final oy = (row + 0.15) * pitch;
          _drawLedDot(
            canvas,
            Offset(ecx + ox, eyeY + oy),
            dotR * 0.96,
            _ledCore,
            0.94,
            warmHalo: true,
          );
        }
      }
    }
  }

  void _paintSpeakingLedEqualizer(
    Canvas canvas,
    double cx,
    double mouthY,
    double dotR, {
    required bool compact,
  }) {
    final cols = compact ? 5 : 7;
    final half = cols ~/ 2;
    final colStep = dotR * (compact ? 2.55 : 2.38);
    final rowStep = dotR * 2.15;
    final maxHalfRows = compact ? 1 : 2; // up to 5 stacked LED dots in center

    for (var i = 0; i < cols; i++) {
      final offsetCol = i - half;
      final dist = offsetCol.abs() / math.max(1, half);
      final histIdx = (talkHistHead - offsetCol.abs() * 2) % talkHistory.length;
      final histE = talkHistory[histIdx < 0 ? histIdx + talkHistory.length : histIdx];
      final osc = 0.5 + 0.5 * math.sin(t * 11.5 + i * 1.15);
      final env = (1.0 - dist * 0.52).clamp(0.35, 1.0);
      final level = ((energy * 0.65 + histE * 0.35) * 0.72 + osc * 0.28) * env;
      final halfDots = (level * (maxHalfRows + 0.75)).round().clamp(0, maxHalfRows);

      final x = cx + offsetCol * colStep;
      for (var row = -halfDots; row <= halfDots; row++) {
        final isCenter = row == 0;
        final c = isCenter ? _ledCore : _ledWarm;
        final a = isCenter ? 0.98 : (0.86 - row.abs() * 0.14).clamp(0.45, 0.95);
        _drawLedDot(
          canvas,
          Offset(x, mouthY + row * rowStep),
          dotR * (isCenter ? 0.96 : 0.86),
          c,
          a,
          warmHalo: isCenter,
        );
      }
    }
  }

  /// Fast 2-pass luminous micro-LED renderer (zero slow Gaussian blur shaders!).
  void _drawLedDot(
    Canvas canvas,
    Offset c,
    double rad,
    Color color,
    double alpha, {
    required bool warmHalo,
  }) {
    final a = alpha.clamp(0.0, 1.0);
    if (a <= 0.01) return;
    if (warmHalo) {
      canvas.drawCircle(
        c,
        rad * 1.85,
        Paint()..color = color.withValues(alpha: a * 0.22),
      );
    }
    canvas.drawCircle(
      c,
      rad,
      Paint()..color = color.withValues(alpha: a),
    );
  }

  @override
  bool shouldRepaint(covariant _TarkhDotMascotPainter old) => true;
}
