import { useState, useRef, useEffect, useCallback } from "react";
import { useNavigate } from "react-router-dom";
import axios from "axios";
import { API_BASE, getWebSocketUrl } from "../utils/apiConfig";

const FRAME_INTERVAL_MS = 200; // ~5 FPS target
const MAX_STREAM_SIDE = 640;
const JPEG_QUALITY = 0.75;
const STALE_TIMEOUT_MS = 6000;
const STABILITY_WINDOW = 5;
const STABILITY_MIN_HITS = 3;

const PRIORITY_LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"];

const PRIORITY_COLORS = {
  LOW:      { hex: "#27ae60", bg: "#eafaf1", border: "#a9dfbf", label: "LOW",      icon: "👁️" },
  MEDIUM:   { hex: "#eab308", bg: "#fefae6", border: "#f9e79f", label: "MEDIUM",   icon: "🔧" },
  HIGH:     { hex: "#e67e22", bg: "#fef5ec", border: "#fad7a0", label: "HIGH",     icon: "⚠️" },
  CRITICAL: { hex: "#c0392b", bg: "#fdecea", border: "#f1948a", label: "CRITICAL", icon: "🚨" },
  CLEAR:    { hex: "#27ae60", bg: "#eafaf1", border: "#a9dfbf", label: "CLEAR",    icon: "✅" },
};

const ACTION_BY_PRIORITY = {
  LOW:      "Monitor",
  MEDIUM:   "Schedule Repair",
  HIGH:     "Immediate Maintenance",
  CRITICAL: "Emergency Response Required",
  CLEAR:    "No action needed",
};

function computeStableAssessment(frames) {
  const windowFrames = frames.slice(-STABILITY_WINDOW);
  const positiveFrames = windowFrames.filter((f) => f.pothole_count > 0);
  const isStable = positiveFrames.length >= STABILITY_MIN_HITS;

  if (!isStable) {
    return {
      isStable: false,
      hitsInWindow: positiveFrames.length,
      windowSize: windowFrames.length,
      stablePriority: "CLEAR",
      stableAction: "No action needed",
      isCriticalAlert: false,
    };
  }

  // Pick the highest priority supported by at least 3 of the most recent 5 frames.
  let stablePriority = "LOW";
  for (let idx = PRIORITY_LEVELS.length - 1; idx >= 0; idx -= 1) {
    const candidate = PRIORITY_LEVELS[idx];
    const countAtOrAbove = windowFrames.filter((f) => {
      const fIdx = PRIORITY_LEVELS.indexOf(f.overall_priority);
      return fIdx >= idx;
    }).length;
    if (countAtOrAbove >= STABILITY_MIN_HITS) {
      stablePriority = candidate;
      break;
    }
  }

  return {
    isStable: true,
    hitsInWindow: positiveFrames.length,
    windowSize: windowFrames.length,
    stablePriority,
    stableAction: ACTION_BY_PRIORITY[stablePriority] || "Monitor",
    isCriticalAlert: stablePriority === "CRITICAL",
  };
}

function getContainedVideoRect(video) {
  const cw = video.clientWidth || 0;
  const ch = video.clientHeight || 0;
  const vw = video.videoWidth || 0;
  const vh = video.videoHeight || 0;
  if (!cw || !ch || !vw || !vh) {
    return { cw, ch, offsetX: 0, offsetY: 0, drawW: cw, drawH: ch };
  }
  const videoRatio = vw / vh;
  const boxRatio = cw / ch;
  if (videoRatio > boxRatio) {
    const drawW = cw;
    const drawH = cw / videoRatio;
    return { cw, ch, offsetX: 0, offsetY: (ch - drawH) / 2, drawW, drawH };
  }
  const drawH = ch;
  const drawW = ch * videoRatio;
  return { cw, ch, offsetX: (cw - drawW) / 2, offsetY: 0, drawW, drawH };
}

export default function LiveDetectPage() {
  const navigate = useNavigate();

  // DOM & streaming refs
  const videoRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const wsRef = useRef(null);
  const streamingActiveRef = useRef(false);
  const inFlightRef = useRef(false);
  const nextFrameTimerRef = useRef(null);
  const lastFrameSentAtRef = useRef(0);
  const lastResponseAtRef = useRef(0);
  const fpsTimestampsRef = useRef([]);
  const recentFramesRef = useRef([]);
  const currentResultRef = useRef(null);
  const currentDeviceIdRef = useRef(null);

  // UI state
  const [healthLoading, setHealthLoading] = useState(true);
  const [modelStatus, setModelStatus] = useState({
    checked: false,
    available: true,
    error: "",
    modelPath: "",
  });

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraStarting, setCameraStarting] = useState(false);
  const [facingMode, setFacingMode] = useState("environment");
  const [cameraError, setCameraError] = useState("");
  const [hasMultipleCameras, setHasMultipleCameras] = useState(false);

  const [wsState, setWsState] = useState("disconnected"); // disconnected | connecting | connected | error
  const [backendError, setBackendError] = useState("");

  const [inferenceMs, setInferenceMs] = useState(null);
  const [observedFps, setObservedFps] = useState(0);
  const [liveResult, setLiveResult] = useState(null);
  const [staleBoxes, setStaleBoxes] = useState(false);
  const [stability, setStability] = useState(() => computeStableAssessment([]));
  const [capturingReport, setCapturingReport] = useState(false);

  const clearOverlayCanvas = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, []);

  const drawDetectionsOverlay = useCallback((result) => {
    const canvas = overlayCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const { cw, ch, offsetX, offsetY, drawW, drawH } = getContainedVideoRect(video);
    if (!cw || !ch) return;

    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.round(cw * dpr);
    const targetH = Math.round(ch * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    if (!result || !Array.isArray(result.detections) || result.detections.length === 0) {
      return;
    }

    const srcW = result.frame_width || video.videoWidth || 640;
    const srcH = result.frame_height || video.videoHeight || 480;
    const scaleX = drawW / srcW;
    const scaleY = drawH / srcH;

    result.detections.forEach((det) => {
      const [x1, y1, x2, y2] = det.bbox || [0, 0, 0, 0];
      const dx = offsetX + x1 * scaleX;
      const dy = offsetY + y1 * scaleY;
      const dw = Math.max(2, (x2 - x1) * scaleX);
      const dh = Math.max(2, (y2 - y1) * scaleY);

      const pCfg = PRIORITY_COLORS[det.priority] || PRIORITY_COLORS.LOW;
      const boxColor = pCfg.hex;

      // Bounding box
      ctx.lineWidth = 3;
      ctx.strokeStyle = boxColor;
      ctx.strokeRect(dx, dy, dw, dh);

      // Subtle translucent fill
      ctx.fillStyle = `${boxColor}22`;
      ctx.fillRect(dx, dy, dw, dh);

      // Label badge: "Pothole 91% • Severe"
      const confPct = Math.round((det.confidence || 0) * 100);
      const label = `Pothole ${confPct}% • ${det.severity || "Detected"}`;
      ctx.font = "600 13px 'Noto Sans', sans-serif";
      const textMetrics = ctx.measureText(label);
      const padX = 8;
      const boxH = 22;
      const boxW = textMetrics.width + padX * 2;
      const labelY = dy - boxH >= 0 ? dy - boxH : dy;
      const labelX = Math.max(0, Math.min(dx, cw - boxW));

      ctx.fillStyle = boxColor;
      ctx.fillRect(labelX, labelY, boxW, boxH);

      ctx.fillStyle = det.priority === "MEDIUM" ? "#1a1a2e" : "#ffffff";
      ctx.textBaseline = "middle";
      ctx.fillText(label, labelX + padX, labelY + boxH / 2);
    });
  }, []);

  const stopStreamingResources = useCallback(() => {
    streamingActiveRef.current = false;
    inFlightRef.current = false;

    if (nextFrameTimerRef.current) {
      clearTimeout(nextFrameTimerRef.current);
      nextFrameTimerRef.current = null;
    }

    if (wsRef.current) {
      const ws = wsRef.current;
      wsRef.current = null;
      ws.onopen = null;
      ws.onmessage = null;
      ws.onerror = null;
      ws.onclose = null;
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        try {
          ws.close(1000, "Client stopped camera");
        } catch {
          // ignore close errors
        }
      }
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {
          // ignore stop errors
        }
      });
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    currentDeviceIdRef.current = null;
    fpsTimestampsRef.current = [];
    recentFramesRef.current = [];
    currentResultRef.current = null;
    lastResponseAtRef.current = 0;

    clearOverlayCanvas();
    setCameraActive(false);
    setWsState("disconnected");
    setObservedFps(0);
    setInferenceMs(null);
    setLiveResult(null);
    setStaleBoxes(false);
    setStability(computeStableAssessment([]));
  }, [clearOverlayCanvas]);

  const checkHealth = useCallback(async () => {
    setHealthLoading(true);
    try {
      const res = await axios.get(`${API_BASE}/health`, { timeout: 45000 });
      const data = res.data || {};
      const available = Boolean(data.model_loaded);
      setModelStatus({
        checked: true,
        available,
        error: available
          ? ""
          : data.model_error || "AI model (best.pt) is missing or not loaded on the backend.",
        modelPath: data.model_path || data.model || "best.pt",
      });
      return available;
    } catch {
      setModelStatus({
        checked: true,
        available: false,
        error: `Cannot reach backend at ${API_BASE}. Ensure FastAPI is running.`,
        modelPath: "",
      });
      return false;
    } finally {
      setHealthLoading(false);
    }
  }, []);

  // Check backend & model health on mount; cleanup all tracks/WS on unmount
  useEffect(() => {
    checkHealth();
    if (navigator.mediaDevices?.enumerateDevices) {
      navigator.mediaDevices.enumerateDevices()
        .then((devices) => {
          const cams = devices.filter((d) => d.kind === "videoinput");
          setHasMultipleCameras(cams.length > 1);
        })
        .catch(() => {});
    }
    return () => {
      stopStreamingResources();
    };
  }, [checkHealth, stopStreamingResources]);

  // Keep overlay canvas aligned if video element resizes
  useEffect(() => {
    const video = videoRef.current;
    if (!video || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      if (currentResultRef.current && !staleBoxes) {
        drawDetectionsOverlay(currentResultRef.current);
      }
    });
    observer.observe(video);
    return () => observer.disconnect();
  }, [drawDetectionsOverlay, staleBoxes]);

  // Clear stale boxes if no backend response arrives for > 6 seconds
  useEffect(() => {
    if (!cameraActive) return;
    const watchdog = setInterval(() => {
      if (
        lastResponseAtRef.current > 0 &&
        Date.now() - lastResponseAtRef.current > STALE_TIMEOUT_MS
      ) {
        if (currentResultRef.current) {
          currentResultRef.current = null;
          clearOverlayCanvas();
          setLiveResult(null);
          setObservedFps(0);
          setStaleBoxes(true);
        }
      }
    }, 250);
    return () => clearInterval(watchdog);
  }, [cameraActive, clearOverlayCanvas]);

  const sendNextFrame = useCallback(() => {
    if (!streamingActiveRef.current) return;
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (inFlightRef.current) return; // Strictly wait for preceding response

    const video = videoRef.current;
    if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      nextFrameTimerRef.current = setTimeout(sendNextFrame, 100);
      return;
    }

    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement("canvas");
    }
    const captureCanvas = captureCanvasRef.current;

    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const longestSide = Math.max(vw, vh);
    const scale = longestSide > MAX_STREAM_SIDE ? MAX_STREAM_SIDE / longestSide : 1;
    const targetW = Math.max(1, Math.round(vw * scale));
    const targetH = Math.max(1, Math.round(vh * scale));

    captureCanvas.width = targetW;
    captureCanvas.height = targetH;
    const ctx = captureCanvas.getContext("2d");
    if (!ctx) {
      nextFrameTimerRef.current = setTimeout(sendNextFrame, FRAME_INTERVAL_MS);
      return;
    }

    ctx.drawImage(video, 0, 0, targetW, targetH);

    inFlightRef.current = true;
    lastFrameSentAtRef.current = performance.now();

    captureCanvas.toBlob(
      (blob) => {
        const activeWs = wsRef.current;
        if (
          !streamingActiveRef.current ||
          !activeWs ||
          activeWs.readyState !== WebSocket.OPEN ||
          !blob
        ) {
          inFlightRef.current = false;
          return;
        }
        try {
          activeWs.send(blob); // Binary JPEG frame (no Base64)
        } catch {
          inFlightRef.current = false;
        }
      },
      "image/jpeg",
      JPEG_QUALITY
    );
  }, []);

  const connectWebSocket = useCallback(() => {
    if (!streamingActiveRef.current) return;
    if (wsRef.current) {
      try {
        wsRef.current.close();
      } catch {
        // ignore
      }
      wsRef.current = null;
    }

    const wsUrl = getWebSocketUrl("/ws/live-detect");
    setWsState("connecting");
    setBackendError("");
    inFlightRef.current = false;

    let ws;
    try {
      ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
    } catch (err) {
      setWsState("error");
      setBackendError(`Could not open WebSocket connection: ${err.message}`);
      return;
    }

    wsRef.current = ws;

    ws.onopen = () => {
      if (!streamingActiveRef.current || wsRef.current !== ws) return;
      setWsState("connected");
      setBackendError("");
      inFlightRef.current = false;
      sendNextFrame();
    };

    ws.onmessage = (event) => {
      if (!streamingActiveRef.current || wsRef.current !== ws) return;
      inFlightRef.current = false;

      let payload;
      try {
        payload = JSON.parse(event.data);
      } catch {
        setBackendError("Received malformed JSON response from backend.");
        return;
      }

      if (payload.type === "error") {
        const msg = payload.detail || "Backend live-detection error.";
        setBackendError(msg);
        if (payload.code === "model_unavailable") {
          setModelStatus((prev) => ({ ...prev, checked: true, available: false, error: msg }));
          setWsState("error");
          return;
        }
      } else if (payload.type === "detection_result") {
        const now = Date.now();
        lastResponseAtRef.current = now;
        setStaleBoxes(false);
        setBackendError("");
        setInferenceMs(payload.inference_ms ?? null);

        // Compute observed FPS over the last 2 seconds of processed responses
        const stamps = fpsTimestampsRef.current;
        stamps.push(now);
        while (stamps.length > 0 && now - stamps[0] > 2000) {
          stamps.shift();
        }
        if (stamps.length >= 2) {
          const spanSec = (stamps[stamps.length - 1] - stamps[0]) / 1000;
          setObservedFps(spanSec > 0 ? Number(((stamps.length - 1) / spanSec).toFixed(1)) : 0);
        } else {
          setObservedFps(1.0);
        }

        currentResultRef.current = payload;
        setLiveResult(payload);
        drawDetectionsOverlay(payload);

        // Update 5-frame stability window
        recentFramesRef.current = [
          ...recentFramesRef.current.slice(-(STABILITY_WINDOW - 1)),
          {
            pothole_count: payload.pothole_count || 0,
            overall_priority: payload.overall_priority || "CLEAR",
            recommended_action: payload.recommended_action || "No action needed",
          },
        ];
        setStability(computeStableAssessment(recentFramesRef.current));
      }

      // Pace next frame to ~5 FPS (200 ms) only AFTER backend response arrived
      const elapsed = performance.now() - lastFrameSentAtRef.current;
      const waitMs = Math.max(0, FRAME_INTERVAL_MS - elapsed);
      nextFrameTimerRef.current = setTimeout(sendNextFrame, waitMs);
    };

    ws.onerror = () => {
      if (wsRef.current !== ws) return;
      inFlightRef.current = false;
      setWsState("error");
      setBackendError(`WebSocket error connecting to ${wsUrl}. Check that the FastAPI backend is running.`);
    };

    ws.onclose = (evt) => {
      if (wsRef.current !== ws) return;
      wsRef.current = null;
      inFlightRef.current = false;
      if (nextFrameTimerRef.current) {
        clearTimeout(nextFrameTimerRef.current);
        nextFrameTimerRef.current = null;
      }
      clearOverlayCanvas();
      currentResultRef.current = null;
      setObservedFps(0);

      if (streamingActiveRef.current) {
        setWsState("disconnected");
        if (evt.code !== 1000 && !backendError) {
          setBackendError(
            evt.reason || `WebSocket disconnected (code ${evt.code}). Click Reconnect to retry.`
          );
        }
      } else {
        setWsState("disconnected");
      }
    };
  }, [backendError, clearOverlayCanvas, drawDetectionsOverlay, sendNextFrame]);

  const startCameraWithMode = useCallback(
    async (targetFacingMode, preferredDeviceId = null) => {
      setCameraError("");
      setBackendError("");

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setCameraError("Camera API (getUserMedia) is unavailable in this browser or requires HTTPS/localhost.");
        return;
      }

      setCameraStarting(true);

      // Always stop existing tracks before acquiring a new camera stream
      stopStreamingResources();

      const modelReady = await checkHealth();
      if (!modelReady) {
        setCameraStarting(false);
        return;
      }

      try {
        const videoConstraints = preferredDeviceId
          ? { deviceId: { exact: preferredDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { facingMode: { ideal: targetFacingMode }, width: { ideal: 1280 }, height: { ideal: 720 } };

        const stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false, // Video only; never request audio
        });

        streamRef.current = stream;
        const activeTrack = stream.getVideoTracks()[0];
        currentDeviceIdRef.current = activeTrack?.getSettings?.().deviceId || null;

        if (navigator.mediaDevices.enumerateDevices) {
          navigator.mediaDevices.enumerateDevices()
            .then((devices) => {
              const cams = devices.filter((d) => d.kind === "videoinput");
              setHasMultipleCameras(cams.length > 1);
            })
            .catch(() => {});
        }

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => {});
        }

        streamingActiveRef.current = true;
        setFacingMode(targetFacingMode);
        setCameraActive(true);
        connectWebSocket();
      } catch (err) {
        stopStreamingResources();
        if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
          setCameraError("Camera permission denied. Please allow camera access in your browser settings and try again.");
        } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
          setCameraError("No camera device was found on this device.");
        } else if (err.name === "NotReadableError" || err.name === "TrackStartError") {
          setCameraError("Camera is currently in use by another application or could not be started.");
        } else if (err.name === "OverconstrainedError") {
          setCameraError("Requested camera mode is not supported on this device.");
        } else {
          setCameraError(`Unable to access camera: ${err.message || err.name}`);
        }
      } finally {
        setCameraStarting(false);
      }
    },
    [checkHealth, connectWebSocket, stopStreamingResources]
  );

  const handleStartCamera = () => {
    startCameraWithMode(facingMode);
  };

  const handleStopCamera = () => {
    stopStreamingResources();
    setCameraError("");
  };

  const handleSwitchCamera = async () => {
    const nextFacing = facingMode === "environment" ? "user" : "environment";
    let nextDeviceId = null;

    if (navigator.mediaDevices?.enumerateDevices) {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter((d) => d.kind === "videoinput");
        setHasMultipleCameras(videoDevices.length > 1);
        if (videoDevices.length > 1 && currentDeviceIdRef.current) {
          const currentIdx = videoDevices.findIndex((d) => d.deviceId === currentDeviceIdRef.current);
          if (currentIdx >= 0) {
            nextDeviceId = videoDevices[(currentIdx + 1) % videoDevices.length].deviceId;
          }
        }
      } catch {
        // Fallback to facingMode toggle
      }
    }

    startCameraWithMode(nextFacing, nextDeviceId);
  };

  const handleCaptureAndReport = () => {
    if (!cameraActive || !stability.isStable || !videoRef.current) return;
    const video = videoRef.current;
    if (!video.videoWidth || !video.videoHeight) return;

    setCapturingReport(true);

    const snapCanvas = document.createElement("canvas");
    snapCanvas.width = video.videoWidth;
    snapCanvas.height = video.videoHeight;
    const ctx = snapCanvas.getContext("2d");
    if (!ctx) {
      setCapturingReport(false);
      return;
    }
    ctx.drawImage(video, 0, 0, snapCanvas.width, snapCanvas.height);

    snapCanvas.toBlob(
      (blob) => {
        if (!blob) {
          setCapturingReport(false);
          setCameraError("Failed to capture current video frame.");
          return;
        }
        const capturedFile = new File([blob], `live_pothole_${Date.now()}.jpg`, {
          type: "image/jpeg",
        });

        const capturedMeta = {
          potholeCount: liveResult?.pothole_count ?? 0,
          priority: stability.stablePriority,
          recommendedAction: stability.stableAction,
          capturedAt: new Date().toISOString(),
        };

        // Stop camera tracks & WS before navigating to /detect
        stopStreamingResources();
        navigate("/detect", {
          state: {
            preloadedFiles: [capturedFile],
            source: "live-detect",
            liveMeta: capturedMeta,
          },
        });
      },
      "image/jpeg",
      0.92
    );
  };

  const currentPriorityKey = liveResult?.overall_priority || "CLEAR";
  const currentPriorityCfg = PRIORITY_COLORS[currentPriorityKey] || PRIORITY_COLORS.CLEAR;
  const stablePriorityCfg = PRIORITY_COLORS[stability.stablePriority] || PRIORITY_COLORS.CLEAR;

  const wsBadgeMeta = {
    disconnected: { text: "Disconnected", cls: "ws-badge-off" },
    connecting:   { text: "Connecting...", cls: "ws-badge-warn" },
    connected:    { text: "Connected", cls: "ws-badge-ok" },
    error:        { text: "Error", cls: "ws-badge-err" },
  }[wsState];

  return (
    <main id="main-content" className="page-wrapper">
      <div className="page-header">
        <div className="breadcrumb">🏠 Home › Live Detection</div>
        <h1 className="page-title">Live Road Pothole Detection</h1>
        <p className="page-subtitle">
          Real-time YOLOv8 pothole detection from your device camera with stability-verified alerts and manual report capture
        </p>
      </div>

      {/* Model Missing / Backend Error Banner */}
      {modelStatus.checked && !modelStatus.available && (
        <div className="live-alert-banner live-alert-error" role="alert">
          <div>
            <strong>⚠️ Model Unavailable:</strong> {modelStatus.error}
          </div>
          <button className="btn-retry-health" onClick={checkHealth} disabled={healthLoading}>
            {healthLoading ? "Checking..." : "↻ Retry Check"}
          </button>
        </div>
      )}

      {/* Camera Permission / Device Error Banner */}
      {cameraError && (
        <div className="live-alert-banner live-alert-error" role="alert">
          <div>
            <strong>📷 Camera Error:</strong> {cameraError}
          </div>
        </div>
      )}

      {/* Backend / WebSocket Error Banner */}
      {backendError && modelStatus.available && (
        <div className="live-alert-banner live-alert-warn" role="alert">
          <div>
            <strong>🔌 Connection / Backend Notice:</strong> {backendError}
          </div>
          {cameraActive && wsState !== "connected" && (
            <button className="btn-retry-health" onClick={connectWebSocket}>
              ↻ Reconnect WS
            </button>
          )}
        </div>
      )}

      {/* Stable Alert Banner (Only shown after >= 3 of last 5 frames confirm potholes) */}
      {cameraActive && stability.isStable && !staleBoxes && (
        <div
          className="live-stable-alert"
          role="status"
          style={{
            background: stablePriorityCfg.bg,
            borderColor: stablePriorityCfg.hex,
            color: "#1a1a2e",
          }}
        >
          <div className="lsa-left">
            <span className="lsa-icon">{stablePriorityCfg.icon}</span>
            <div>
              <div className="lsa-title" style={{ color: stablePriorityCfg.hex }}>
                {stability.isCriticalAlert
                  ? "CRITICAL ROAD DAMAGE ALERT (Verified)"
                  : `Stable Pothole Detection — ${stability.stablePriority} PRIORITY`}
              </div>
              <div className="lsa-sub">
                Confirmed across {stability.hitsInWindow}/{stability.windowSize} recent frames • Recommended Action:{" "}
                <strong>{stability.stableAction}</strong>
              </div>
            </div>
          </div>
          <div className="lsa-badge" style={{ background: stablePriorityCfg.hex }}>
            {stability.stablePriority}
          </div>
        </div>
      )}

      <div className="live-layout">
        {/* LEFT / MAIN: Live Camera Stage + Controls */}
        <div className="live-stage-col">
          <div className="form-card">
            <div className="form-card-header">
              <span className="form-card-icon">🎥</span>
              <span>Live Camera Stream</span>
              <span className={`ws-status-pill ${wsBadgeMeta.cls}`}>
                WS: {wsBadgeMeta.text}
              </span>
            </div>

            <div className="live-stage-wrapper">
              <div className="live-video-box">
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  className="live-video-el"
                />
                <canvas
                  ref={overlayCanvasRef}
                  className="live-overlay-canvas"
                  aria-hidden="true"
                />
                {!cameraActive && (
                  <div className="live-video-placeholder">
                    <div className="lvp-icon">📷</div>
                    <div className="lvp-title">
                      {cameraStarting ? "Starting Camera..." : "Camera Is Off"}
                    </div>
                    <div className="lvp-sub">
                      {!modelStatus.available && modelStatus.checked
                        ? "Resolve the model error above before starting live detection."
                        : "Click Start Camera to stream frames to YOLOv8 at ~5 FPS. No video is recorded or stored."}
                    </div>
                  </div>
                )}
              </div>

              {/* Camera & Capture Controls */}
              <div className="live-controls-bar">
                {!cameraActive ? (
                  <button
                    className="btn-live-start"
                    onClick={handleStartCamera}
                    disabled={cameraStarting || (modelStatus.checked && !modelStatus.available)}
                  >
                    {cameraStarting ? "⏳ Starting..." : "▶ Start Camera"}
                  </button>
                ) : (
                  <button className="btn-live-stop" onClick={handleStopCamera}>
                    ⏹ Stop Camera
                  </button>
                )}

                <button
                  className="btn-live-switch"
                  onClick={handleSwitchCamera}
                  disabled={!cameraActive || cameraStarting}
                  title={hasMultipleCameras ? "Switch between rear and front camera" : "Switch camera facing mode"}
                >
                  🔄 Switch Camera ({facingMode === "environment" ? "Rear" : "Front"})
                </button>

                <button
                  className="btn-live-capture"
                  onClick={handleCaptureAndReport}
                  disabled={!cameraActive || !stability.isStable || staleBoxes || capturingReport}
                  title={
                    stability.isStable
                      ? "Capture current frame and continue to Report Damage"
                      : "Enabled once potholes are confirmed in at least 3 of 5 recent frames"
                  }
                >
                  {capturingReport ? "⏳ Capturing..." : "📸 Capture & Report"}
                </button>
              </div>

              <div className="live-privacy-note">
                🔒 Privacy-safe: Live frames remain in memory only and are never saved unless you click <strong>Capture & Report</strong>.
              </div>
            </div>
          </div>
        </div>

        {/* RIGHT: Telemetry, Stability & Detections */}
        <div className="live-telemetry-col">
          {/* Live Telemetry Card */}
          <div className="form-card">
            <div className="form-card-header">
              <span className="form-card-icon">📊</span>
              <span>Live Telemetry & Priority</span>
            </div>

            <div className="telemetry-grid">
              <div className="telemetry-cell">
                <div className="tc-label">WebSocket State</div>
                <div className="tc-value">{wsBadgeMeta.text}</div>
              </div>
              <div className="telemetry-cell">
                <div className="tc-label">Model Inference</div>
                <div className="tc-value">{inferenceMs !== null ? `${inferenceMs} ms` : "—"}</div>
              </div>
              <div className="telemetry-cell">
                <div className="tc-label">Observed FPS</div>
                <div className="tc-value">{cameraActive ? `${observedFps.toFixed(1)} FPS` : "0.0 FPS"}</div>
              </div>
              <div className="telemetry-cell">
                <div className="tc-label">Pothole Count</div>
                <div className="tc-value tc-big">
                  {cameraActive && liveResult && !staleBoxes ? liveResult.pothole_count : 0}
                </div>
              </div>
            </div>

            {/* Overall Frame Priority */}
            <div
              className="live-priority-summary"
              style={{
                background: currentPriorityCfg.bg,
                borderColor: currentPriorityCfg.border,
              }}
            >
              <div>
                <div className="lps-label">Current Frame Priority</div>
                <div className="lps-priority" style={{ color: currentPriorityCfg.hex }}>
                  {currentPriorityCfg.icon} {cameraActive && liveResult && !staleBoxes ? currentPriorityKey : "CLEAR"}
                </div>
              </div>
              <div className="lps-action">
                {cameraActive && liveResult && !staleBoxes
                  ? liveResult.recommended_action
                  : staleBoxes
                  ? "Stale boxes cleared (>6s without response)"
                  : "Waiting for live frames"}
              </div>
            </div>

            {/* Stability Meter */}
            <div className="stability-box">
              <div className="stab-header">
                <span>Detection Stability (≥ {STABILITY_MIN_HITS} of {STABILITY_WINDOW} frames)</span>
                <span className={`stab-chip ${stability.isStable ? "stab-ready" : "stab-wait"}`}>
                  {stability.isStable ? "✅ Stable" : `${stability.hitsInWindow}/${STABILITY_WINDOW} hits`}
                </span>
              </div>
              <div className="stab-bar-track">
                <div
                  className="stab-bar-fill"
                  style={{
                    width: `${Math.min(100, (stability.hitsInWindow / STABILITY_WINDOW) * 100)}%`,
                    background: stability.isStable ? "#138808" : "#f39c12",
                  }}
                />
              </div>
              <div className="stab-hint">
                {stability.isStable
                  ? "Capture & Report is enabled. Click it to pass this frame to the official reporting workflow."
                  : "Single-frame spikes are filtered out. Hold steady over road damage to enable Capture & Report."}
              </div>
            </div>
          </div>

          {/* Current Frame Detections List */}
          <div className="form-card">
            <div className="form-card-header">
              <span className="form-card-icon">🎯</span>
              <span>Detected Potholes (Current Frame)</span>
            </div>
            <div className="det-list-body">
              {!cameraActive || !liveResult || staleBoxes || liveResult.detections?.length === 0 ? (
                <div className="det-empty">
                  {cameraActive
                    ? staleBoxes
                      ? "Stale bounding boxes cleared while awaiting backend response."
                      : "No potholes detected in the current frame."
                    : "Start the camera to inspect live pothole detections."}
                </div>
              ) : (
                liveResult.detections.map((det, idx) => {
                  const dCfg = PRIORITY_COLORS[det.priority] || PRIORITY_COLORS.LOW;
                  return (
                    <div
                      key={idx}
                      className="det-row"
                      style={{ borderLeftColor: dCfg.hex, background: dCfg.bg }}
                    >
                      <div className="det-row-main">
                        <strong>Pothole #{idx + 1}</strong>
                        <span>
                          {Math.round(det.confidence * 100)}% • {det.severity}
                        </span>
                      </div>
                      <div className="det-row-meta">
                        <span className="det-pri-tag" style={{ background: dCfg.hex }}>
                          {det.priority}
                        </span>
                        <span className="det-score">Score: {Number(det.score).toFixed(2)}</span>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </div>
      </div>

      <style>{`
        .live-alert-banner {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 1rem;
          padding: 0.85rem 1.25rem;
          border-radius: 8px;
          margin-bottom: 1.25rem;
          font-size: 0.9rem;
          flex-wrap: wrap;
        }
        .live-alert-error {
          background: #fdecea;
          border: 1.5px solid #f1948a;
          color: #922b21;
        }
        .live-alert-warn {
          background: #fef5ec;
          border: 1.5px solid #fad7a0;
          color: #935116;
        }
        .btn-retry-health {
          background: #003366;
          color: #fff;
          border: none;
          padding: 0.45rem 0.9rem;
          border-radius: 6px;
          font-weight: 600;
          cursor: pointer;
          font-family: inherit;
          font-size: 0.82rem;
        }
        .live-stable-alert {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 1rem;
          padding: 1rem 1.25rem;
          border: 2px solid;
          border-radius: 10px;
          margin-bottom: 1.25rem;
          box-shadow: 0 3px 12px rgba(0, 0, 0, 0.06);
          flex-wrap: wrap;
        }
        .lsa-left { display: flex; align-items: center; gap: 0.85rem; }
        .lsa-icon { font-size: 1.8rem; }
        .lsa-title { font-weight: 800; font-size: 0.98rem; }
        .lsa-sub { font-size: 0.83rem; color: #4a5568; margin-top: 0.15rem; }
        .lsa-badge {
          color: #fff;
          padding: 0.35rem 1rem;
          border-radius: 20px;
          font-weight: 800;
          font-size: 0.82rem;
          letter-spacing: 0.6px;
        }
        .live-layout {
          display: grid;
          grid-template-columns: 1.35fr 0.95fr;
          gap: 1.75rem;
          align-items: start;
        }
        .ws-status-pill {
          margin-left: auto;
          font-size: 0.75rem;
          font-weight: 700;
          padding: 0.2rem 0.65rem;
          border-radius: 20px;
        }
        .ws-badge-ok   { background: #138808; color: #fff; }
        .ws-badge-warn { background: #f39c12; color: #1a1a2e; }
        .ws-badge-off  { background: rgba(255,255,255,0.18); color: #e2e8f0; }
        .ws-badge-err  { background: #c0392b; color: #fff; }

        .live-stage-wrapper { padding: 1rem; }
        .live-video-box {
          position: relative;
          width: 100%;
          min-height: 320px;
          max-height: 540px;
          background: #0d1624;
          border-radius: 8px;
          overflow: hidden;
          border: 2px solid #003366;
          display: flex;
          align-items: center;
          justify-content: center;
        }
        .live-video-el {
          width: 100%;
          height: 100%;
          max-height: 536px;
          object-fit: contain;
          display: block;
        }
        .live-overlay-canvas {
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
          pointer-events: none;
        }
        .live-video-placeholder {
          position: absolute;
          inset: 0;
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          text-align: center;
          color: #cbd5e1;
          padding: 2rem;
          background: radial-gradient(circle at center, #14243d 0%, #0b1422 100%);
        }
        .lvp-icon { font-size: 3rem; margin-bottom: 0.6rem; }
        .lvp-title { font-size: 1.05rem; font-weight: 700; color: #fff; margin-bottom: 0.35rem; }
        .lvp-sub { font-size: 0.85rem; max-width: 400px; color: #94a3b8; }

        .live-controls-bar {
          display: flex;
          gap: 0.75rem;
          flex-wrap: wrap;
          margin-top: 1rem;
        }
        .btn-live-start, .btn-live-stop, .btn-live-switch, .btn-live-capture {
          border: none;
          border-radius: 8px;
          padding: 0.72rem 1.15rem;
          font-weight: 700;
          font-size: 0.88rem;
          cursor: pointer;
          font-family: inherit;
          transition: all 0.2s;
        }
        .btn-live-start { background: #003366; color: #fff; }
        .btn-live-start:hover:not(:disabled) { background: #004080; }
        .btn-live-stop { background: #c0392b; color: #fff; }
        .btn-live-stop:hover:not(:disabled) { background: #a93226; }
        .btn-live-switch {
          background: #f0f2f5;
          color: #1a1a2e;
          border: 1.5px solid #cbd5e1;
        }
        .btn-live-switch:hover:not(:disabled) { border-color: #003366; }
        .btn-live-capture {
          margin-left: auto;
          background: #FF6600;
          color: #fff;
          box-shadow: 0 3px 10px rgba(255, 102, 0, 0.3);
        }
        .btn-live-capture:hover:not(:disabled) { background: #e65c00; }
        .btn-live-start:disabled, .btn-live-stop:disabled, .btn-live-switch:disabled, .btn-live-capture:disabled {
          opacity: 0.48;
          cursor: not-allowed;
          box-shadow: none;
        }
        .live-privacy-note {
          margin-top: 0.85rem;
          font-size: 0.78rem;
          color: #4a5568;
          background: #f8f9fa;
          border: 1px solid #dde1e7;
          border-radius: 6px;
          padding: 0.5rem 0.75rem;
        }

        .telemetry-grid {
          display: grid;
          grid-template-columns: 1fr 1fr;
          border-bottom: 1px solid #dde1e7;
        }
        .telemetry-cell {
          padding: 0.9rem 1.1rem;
          border-right: 1px solid #dde1e7;
          border-bottom: 1px solid #dde1e7;
        }
        .telemetry-cell:nth-child(2n) { border-right: none; }
        .telemetry-cell:nth-child(n+3) { border-bottom: none; }
        .tc-label {
          font-size: 0.7rem;
          text-transform: uppercase;
          letter-spacing: 0.5px;
          color: #718096;
          margin-bottom: 0.2rem;
        }
        .tc-value { font-size: 1rem; font-weight: 700; color: #1a1a2e; }
        .tc-big { font-size: 1.35rem; color: #003366; }

        .live-priority-summary {
          margin: 1rem;
          padding: 0.9rem 1rem;
          border-radius: 8px;
          border: 1.5px solid;
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 0.75rem;
          flex-wrap: wrap;
        }
        .lps-label { font-size: 0.72rem; text-transform: uppercase; color: #4a5568; font-weight: 600; }
        .lps-priority { font-size: 1.1rem; font-weight: 800; margin-top: 0.1rem; }
        .lps-action { font-size: 0.83rem; font-weight: 600; color: #1a1a2e; }

        .stability-box {
          padding: 0 1rem 1rem;
        }
        .stab-header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          font-size: 0.8rem;
          font-weight: 600;
          color: #1a1a2e;
          margin-bottom: 0.45rem;
        }
        .stab-chip {
          font-size: 0.74rem;
          font-weight: 700;
          padding: 0.15rem 0.55rem;
          border-radius: 12px;
        }
        .stab-ready { background: #eafaf1; color: #138808; border: 1px solid #a9dfbf; }
        .stab-wait  { background: #fefae6; color: #b7791f; border: 1px solid #f9e79f; }
        .stab-bar-track {
          height: 8px;
          background: #e2e8f0;
          border-radius: 4px;
          overflow: hidden;
          margin-bottom: 0.45rem;
        }
        .stab-bar-fill {
          height: 100%;
          transition: width 0.2s ease;
        }
        .stab-hint { font-size: 0.76rem; color: #718096; }

        .det-list-body { padding: 1rem; display: flex; flex-direction: column; gap: 0.6rem; }
        .det-empty { font-size: 0.85rem; color: #718096; text-align: center; padding: 1rem 0.5rem; }
        .det-row {
          border-left: 4px solid;
          border-radius: 6px;
          padding: 0.65rem 0.85rem;
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 0.75rem;
        }
        .det-row-main { display: flex; flex-direction: column; font-size: 0.84rem; color: #1a1a2e; }
        .det-row-main span { font-size: 0.78rem; color: #4a5568; }
        .det-row-meta { display: flex; align-items: center; gap: 0.5rem; }
        .det-pri-tag {
          color: #fff;
          font-size: 0.7rem;
          font-weight: 800;
          padding: 0.15rem 0.5rem;
          border-radius: 10px;
        }
        .det-score { font-size: 0.78rem; font-weight: 600; color: #4a5568; }

        @media (max-width: 1024px) {
          .live-layout { grid-template-columns: 1fr; }
        }
        @media (max-width: 600px) {
          .btn-live-capture { margin-left: 0; width: 100%; }
        }
      `}</style>
    </main>
  );
}
