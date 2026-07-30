"""
Audio Image Player Widget

An anywidget that displays an image synchronized with audio playback.
Adapted from https://github.com/mike-brady/Spectrogram-Player
"""

import importlib.metadata

import anywidget
import traitlets as tl

try:
    __version__ = importlib.metadata.version("cabrnet")
except importlib.metadata.PackageNotFoundError:
    __version__ = "unknown"


class AudioImagePlayer(anywidget.AnyWidget):
    """
    A widget that displays an image synchronized with audio playback.

    Parameters
    ----------
    image : str
        URL or path to the image.
    audio : str
        URL or path to the audio file.
    width : int, optional
        Width of the player in pixels (default: 500).
    height : int, optional
        Height of the player in pixels (default: 200).
    freq_min : float, optional
        Minimum frequency in kHz (default: 0).
    freq_max : float, optional
        Maximum frequency in kHz (default: 20).
    show_axis : bool, optional
        Whether to show the frequency axis (default: True).
    axis_width : int, optional
        Width of the frequency axis in pixels (default: 30).
    background_color : str, optional
        CSS background color for the image viewport. By default the
        viewport is transparent.
    window_duration : float, optional
        Duration in milliseconds shown by the viewport. When omitted, the entire
        audio duration is shown.
    """

    _css = """
.spectrogram-player {
  display: flex;
  flex-direction: column;
  max-width: 100%;
  overflow: hidden;
}
.sp-viewer {
  position: relative;
  flex: 0 0 auto;
  overflow: hidden;
  background-repeat: no-repeat;
  border: 1px solid #333;
  box-sizing: border-box;
  max-width: 100%;
}
.sp-axis {
  position: absolute;
}
.sp-timeBar {
  width: 1px;
  position: absolute;
  top: 0;
  bottom: 0;
  left: 50%;
  transform: translateX(-50%);
  background-color: rgba(255, 50, 50, 0.95);
  pointer-events: none;
  z-index: 25;
}
.sp-minimap {
  position: relative;
  flex: 0 0 auto;
  margin-top: 6px;
  border: 1px solid #333;
  background-repeat: no-repeat;
  background-size: 100% 100%;
  background-position: center;
  opacity: 0.8;
  cursor: e-resize;
  box-sizing: border-box;
}
.sp-minimap:hover {
  cursor: e-resize;
}
.sp-minimap-window {
  position: absolute;
  top: 0;
  bottom: 0;
  border: 1px solid rgba(255,255,255,0.8);
  background: rgba(255,255,255,0.12);
  pointer-events: none;
  z-index: 10;
}
.sp-minimap-cursor {
  position: absolute;
  top: 0;
  bottom: 0;
  border-left: 1px dotted red;
  opacity: 0.8;
  transform: translateX(-50%);
  background: rgba(255, 50, 50, 0.98);
  pointer-events: none;
  z-index: 30;
}
"""

    _esm = """
const spectrogram_player = {
  defaultWidth: 500,
  defaultHeight: 200,
  defaultFreqMin: 0,
  defaultFreqMax: 20,
  defaultAxisWidth: 30,
  defaultAxisDivisionHeight: 40,
  defaultAxisSmoothing: 2,

  players: {},

  init: function () {
    let players = document.getElementsByClassName('spectrogram-player');
    for (let i = 0; i < players.length; i++) {
      const player = players[i];

      // Skip if already initialized
      if (player.dataset.initialized) continue;

      // Use a unique player ID
      const playerId = 'sp_' + Date.now() + '_' + i;
      player.dataset.initialized = playerId;

      const imgElms = player.getElementsByTagName('img');
      if (imgElms.length === 0) {
        this.log('Missing image element');
        continue;
      } else if (imgElms.length > 1) {
        this.log('Found multiple images in player. First image element is assumed to be the spectrogram.')
      }
      const img = imgElms[0];

      const audioElms = player.getElementsByTagName('audio');
      if (audioElms.length === 0) {
        this.log('Missing audio element');
        continue;
      } else if (audioElms.length !== 1) {
        this.log('Found multiple audio elements in player. First audio element is assumed to be the audio file.')
      }
      const audio = audioElms[0];

      const width = (player.getAttribute('data-width')) ? player.getAttribute('data-width') : this.defaultWidth;
      const height = (player.getAttribute('data-height')) ? player.getAttribute('data-height') : this.defaultHeight;
      const freqMin = (player.getAttribute('data-freq-min')) ? player.getAttribute('data-freq-min') : this.defaultFreqMin;
      const freqMax = (player.getAttribute('data-freq-max')) ? player.getAttribute('data-freq-max') : this.defaultFreqMax;
      const axisWidth = (player.getAttribute('data-axis-width')) ? player.getAttribute('data-axis-width') : this.defaultAxisWidth;
      const axisDivisionHeight = (player.getAttribute('data-axis-division-height')) ? player.getAttribute('data-axis-division-height') : this.defaultAxisDivisionHeight;
      const axisSmoothing = (player.getAttribute('data-axis-smoothing')) ? player.getAttribute('data-axis-smoothing') : this.defaultAxisSmoothing;

      audio.style.width = width + 'px';

      //Create viewer element
      const viewer = document.createElement('div');
      viewer.className = 'sp-viewer';

      viewer.style.width = width + 'px';
      viewer.style.height = height + 'px';

      viewer.style.backgroundImage = `url('${img.src}')`;
      viewer.style.backgroundPosition = width / 2 + 'px';
      viewer.style.backgroundSize = 'auto ' + height + 'px';

      if (axisWidth > 0) {
        let divisions = Math.floor(height / axisDivisionHeight);
        if (axisSmoothing !== 0)
          divisions = this.smoothAxis(freqMax - freqMin, divisions, [0, .5, .25], axisSmoothing);

        const axis = this.drawAxis(axisWidth, height, freqMin, freqMax, divisions, 'kHz');
        axis.className = 'sp-axis';
        viewer.appendChild(axis);
      }

      const timeBar = document.createElement('div');
      timeBar.className = 'sp-timeBar';
      // Inline styles to guarantee visibility even if stylesheet is stale/missing
      timeBar.style.position = 'absolute';
      timeBar.style.top = '0';
      timeBar.style.bottom = '0';
      timeBar.style.left = '50%';
      timeBar.style.transform = 'translateX(-50%)';
      timeBar.style.width = '3px';
      timeBar.style.background = 'rgba(255, 50, 50, 0.95)';
      timeBar.style.zIndex = '20';
      timeBar.style.pointerEvents = 'none';
      timeBar.style.boxShadow = '0 0 0 1px rgba(255,255,255,0.6)';
      viewer.appendChild(timeBar);

      player.insertBefore(viewer, player.firstChild);

      this.players[playerId] = {
        'viewer': viewer,
        'audio': audio,
        'interval': null,
        'spectrogram': {
          'original_width': img.width,
          'original_height': img.height
        }
      }
      imgElms[0].parentNode.removeChild(imgElms[0]);

      audio.addEventListener('play', function () {
        spectrogram_player.startPlayer(playerId);
      })
      audio.addEventListener('seeking', function () {
        spectrogram_player.positionSpectrogram(playerId);
      })
      audio.addEventListener('pause', function () {
        spectrogram_player.stopPlayer(playerId);
      })
    }
  },

  log: function(message) {
    console.log(`[Spectrogram Player] ${message}`)
  },

  startPlayer: function (player_id) {
    let player = this.players[player_id];
    if (player.interval === null) {
      this.players[player_id]['interval'] = setInterval(
          function () {
            spectrogram_player.positionSpectrogram(player_id)
          },
          33
      );
    }
  },

  stopPlayer: function (player_id) {
    let player = this.players[player_id];
    if (player.interval !== null) {
      clearInterval(player.interval);
      player.interval = null;
    }
  },

  positionSpectrogram: function (player_id) {
    let player = this.players[player_id];
    let viewer = player.viewer;
    let timeBar = player.timeBar;
    let audio = player.audio;

    const viewerWidth = viewer.offsetWidth;
    const duration = audio.duration;
    if (!duration || !isFinite(duration)) return;

    const requestedWindowDurationMs = player.windowDuration;
    const requestedWindowDuration = requestedWindowDurationMs && requestedWindowDurationMs > 0
      ? requestedWindowDurationMs / 1000
      : null;
    const visibleDuration = requestedWindowDuration
      ? Math.min(duration, requestedWindowDuration)
      : duration;
    const spectWidth = viewerWidth * duration / visibleDuration;
    const currentTime = Math.max(0, Math.min(duration, audio.currentTime));
    const maxWindowStart = Math.max(0, duration - visibleDuration);
    const windowStart = Math.max(
      0,
      Math.min(maxWindowStart, currentTime - visibleDuration / 2),
    );
    const currentRatio = currentTime / duration;
    const playheadX = (currentTime - windowStart) / visibleDuration * viewerWidth;

    viewer.style.backgroundSize = spectWidth + 'px ' + viewer.offsetHeight + 'px';
    viewer.style.backgroundPositionX = -(windowStart / duration * spectWidth) + 'px';
    timeBar.style.left = playheadX + 'px';

    // Update minimap cursor/viewport
    if (player.minimap && player.minimapCursor && player.minimapWindow) {
      const mapWidth = player.minimap.clientWidth;
      const x = currentRatio * mapWidth;
      player.minimapCursor.style.left = x + 'px';

      const visibleRatio = visibleDuration / duration;
      const windowWidth = Math.max(8, visibleRatio * mapWidth);
      const windowLeft = windowStart / duration * mapWidth;
      player.minimapWindow.style.width = windowWidth + 'px';
      player.minimapWindow.style.left = windowLeft + 'px';
    }
  },

  seekFromMinimap: function (player_id, event) {
    const player = this.players[player_id];
    if (!player) return;

    const minimap = player.minimap;
    const audio = player.audio;
    const duration = audio.duration;
    if (!duration || !isFinite(duration)) return;

    const rect = minimap.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const ratio = Math.max(0, Math.min(1, x / rect.width));
    audio.currentTime = ratio * duration;
    this.positionSpectrogram(player_id);
  },

  smoothAxis: function (range, baseDivision, allowedDecimals, distance) {
    if(distance === 0)
      return baseDivision;

    let subtractFirst = (distance >= 0);

    for(let i = 0; i <= distance; i++) {
      let d1 = (subtractFirst) ? baseDivision - i : baseDivision + i;
      let d2 = (subtractFirst) ? baseDivision + i : baseDivision - i;
      let decimal;

      if(d1 > 0) {
        decimal = this.quotientDecimal(range, d1, 4)
        if (allowedDecimals.indexOf(decimal) > -1)
          return d1;
      }

      if(d2 > 0) {
        decimal = this.quotientDecimal(range, d2, 4)
        if (allowedDecimals.indexOf(decimal) > -1)
          return d2;
      }
    }

    return baseDivision;
  },

  drawAxis: function (width, height, min, max, divisions, unit) {
    let axis = document.createElement('canvas');
    axis.width = width;
    axis.height = height;

    let ctx = axis.getContext('2d');

    ctx.fillStyle = 'rgba(0,0,0,.1)';
    ctx.fillRect(0, 0, width, height);

    ctx.font = '12px Arial';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillStyle = 'rgb(100,100,100)';
    ctx.strokeStyle = 'rgb(100,100,100)';

    let range = max - min;

    for (let i = 0; i < divisions; i++) {
      let y = Math.round(height / divisions * i);
      ctx.moveTo(0, y + .5);
      ctx.lineTo(width, y + .5);
      ctx.stroke();

      let curVal = (divisions - i) * range / divisions + min * 1;

      ctx.fillText(String(Math.round(curVal * 100) / 100), width, y);
    }

    ctx.textBaseline = 'bottom';
    ctx.fillText(unit, width, height);

    return axis;
  },

  quotientDecimal: function (dividend, divisor, precision) {
    let quotient = dividend / divisor;
    let b;

    if (precision === undefined)
      b = 1;
    else
      b = Math.pow(10, precision);

    return Math.round(quotient % 1 * b) / b;
  }
};

export function render({ model, el }) {
  const image_src = model.get('image_src');
  const audio_src = model.get('audio_src');
  const width = model.get('width');
  const height = model.get('height');
  const freq_min = model.get('freq_min');
  const freq_max = model.get('freq_max');
  const show_axis = model.get('show_axis');
  const axis_width = model.get('axis_width');
  const background_color = model.get('background_color');
  const window_duration = model.get('window_duration');

  const container = document.createElement('div');
  container.className = 'spectrogram-player';
  container.style.width = width + 'px';
  container.style.maxWidth = '100%';
  container.style.boxSizing = 'border-box';

  const audio = document.createElement('audio');
  audio.src = audio_src;
  audio.controls = true;
  audio.style.width = '100%';
  audio.style.maxWidth = '100%';
  audio.style.boxSizing = 'border-box';

  const viewer = document.createElement('div');
  viewer.className = 'sp-viewer';
  viewer.style.width = '100%';
  viewer.style.height = height + 'px';
  viewer.style.backgroundImage = `url('${image_src}')`;
  viewer.style.backgroundPositionX = width / 2 + 'px';
  viewer.style.backgroundPositionY = '0px';
  viewer.style.backgroundSize = 'auto ' + height + 'px';
  if (background_color) {
    viewer.style.backgroundColor = background_color;
  }

  if (show_axis && axis_width > 0) {
    let divisions = Math.floor(height / 40);
    if (2 !== 0) divisions = spectrogram_player.smoothAxis(freq_max - freq_min, divisions, [0, .5, .25], 2);
    const axis = spectrogram_player.drawAxis(axis_width, height, freq_min, freq_max, divisions, 'kHz');
    axis.className = 'sp-axis';
    viewer.appendChild(axis);
  }

  const timeBar = document.createElement('div');
  timeBar.className = 'sp-timeBar';
  viewer.appendChild(timeBar);

  const minimap = document.createElement('div');
  minimap.className = 'sp-minimap';
  minimap.style.width = '100%';
  minimap.style.height = Math.max(1, Math.round(height / 10)) + 'px';
  minimap.style.backgroundImage = `url('${image_src}')`;

  const minimapWindow = document.createElement('div');
  minimapWindow.className = 'sp-minimap-window';
  minimap.appendChild(minimapWindow);

  const minimapCursor = document.createElement('div');
  minimapCursor.className = 'sp-minimap-cursor';
  minimapCursor.style.left = '50%';
  minimap.appendChild(minimapCursor);

  container.appendChild(viewer);
  container.appendChild(minimap);
  container.appendChild(audio);
  el.appendChild(container);

  const imgProbe = new Image();
  imgProbe.src = image_src;

  const playerId = 'sp_' + Date.now() + '_' + Math.floor(Math.random() * 100000);
  const finishSetup = () => {
    const ow = imgProbe.naturalWidth || width;
    const oh = imgProbe.naturalHeight || height;

    spectrogram_player.players[playerId] = {
      viewer,
      minimap,
      minimapWindow,
      minimapCursor,
      timeBar,
      audio,
      interval: null,
      windowDuration: window_duration,
      spectrogram: {
        original_width: ow,
        original_height: oh,
      },
    };

    audio.addEventListener('loadedmetadata', () => spectrogram_player.positionSpectrogram(playerId));
    audio.addEventListener('play', () => spectrogram_player.startPlayer(playerId));
    audio.addEventListener('seeking', () => spectrogram_player.positionSpectrogram(playerId));
    audio.addEventListener('pause', () => spectrogram_player.stopPlayer(playerId));
    audio.addEventListener('timeupdate', () => {
      spectrogram_player.positionSpectrogram(playerId);
      // Sync time_position to model
      const duration = audio.duration;
      if (duration && isFinite(duration)) {
        const pos = audio.currentTime / duration;
        if (Math.abs(pos - model.get('time_position')) > 0.001) {
          model.set('time_position', pos);
          model.save_changes();
        }
      }
    });

    // Sync model time_position to audio
    model.on('change:time_position', () => {
      const duration = audio.duration;
      if (duration && isFinite(duration)) {
        const targetPos = model.get('time_position');
        const currentPos = audio.currentTime / duration;
        if (Math.abs(targetPos - currentPos) > 0.001) {
          audio.currentTime = targetPos * duration;
          spectrogram_player.positionSpectrogram(playerId);
        }
      }
    });

    minimap.addEventListener('mousedown', (e) => {
      spectrogram_player.seekFromMinimap(playerId, e);

      const onMove = (ev) => spectrogram_player.seekFromMinimap(playerId, ev);
      const onUp = () => {
        window.removeEventListener('mousemove', onMove);
        window.removeEventListener('mouseup', onUp);
      };

      window.addEventListener('mousemove', onMove);
      window.addEventListener('mouseup', onUp);
    });

    spectrogram_player.positionSpectrogram(playerId);
  };

  if (imgProbe.complete && imgProbe.naturalWidth > 0) {
    finishSetup();
  } else {
    imgProbe.onload = finishSetup;
    setTimeout(finishSetup, 250);
  }
}

export default { render };
"""

    # Traitlets for the widget
    image_src = tl.Unicode("").tag(sync=True)
    audio_src = tl.Unicode("").tag(sync=True)
    width = tl.Int(500).tag(sync=True)
    height = tl.Int(200).tag(sync=True)
    freq_min = tl.Float(0.0).tag(sync=True)
    freq_max = tl.Float(20.0).tag(sync=True)
    show_axis = tl.Bool(True).tag(sync=True)
    axis_width = tl.Int(30).tag(sync=True)
    background_color = tl.Unicode(None, allow_none=True).tag(sync=True)
    window_duration = tl.Float(None, allow_none=True).tag(sync=True)
    time_position = tl.Float(0.0).tag(sync=True)  # 0.0 - 1.0, synced bidirectionally

    def __init__(
        self,
        image: str,
        audio: str,
        width: int = 500,
        height: int = 200,
        freq_min: float = 0.0,
        freq_max: float = 20.0,
        show_axis: bool = True,
        axis_width: int = 30,
        background_color: str | None = None,
        window_duration: float | None = None,
    ):
        """
        Create an audio image player widget.

        Parameters
        ----------
        image : str
            URL or path to the image.
        audio : str
            URL or path to the audio file.
        width : int
            Width of the player in pixels.
        height : int
            Height of the player in pixels.
        freq_min : float
            Minimum frequency in kHz.
        freq_max : float
            Maximum frequency in kHz.
        show_axis : bool
            Whether to show the frequency axis.
        axis_width : int
            Width of the frequency axis in pixels.
        background_color : str, optional
            CSS background color for the image viewport. Defaults to
            transparent.
        window_duration : float, optional
            Duration in milliseconds shown by the viewport. The playhead moves from
            the left edge to the center, remains centered while the viewport
            scrolls, then moves to the right edge. If omitted, the entire
            audio duration is shown with a moving playhead.
        """
        super().__init__(
            image_src=image,
            audio_src=audio,
            width=width,
            height=height,
            freq_min=freq_min,
            freq_max=freq_max,
            show_axis=show_axis,
            axis_width=axis_width,
            background_color=background_color,
            window_duration=window_duration,
        )
