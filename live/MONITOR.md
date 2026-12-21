# NIFTY monitor

Use the workspace root commands:

```bash
bash start_mux.sh
bash tmux_monitor.sh
bash stop_mux.sh
```

`start_mux.sh` asks for paper or live mode and starts the NIFTY 1 minute
fetcher and signal monitor in the background. `tmux_monitor.sh` shows recent
pane output and logs. `stop_mux.sh` stops only the NIFTY mux session.

The Excel and candle log paths, credential setup, and live order behavior
are documented in [MUX_README.md](MUX_README.md).
