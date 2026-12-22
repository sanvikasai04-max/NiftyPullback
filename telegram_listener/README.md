# Pullback Telegram listener

This is a separate, private Telegram control bot for the Pullback workspace. It
uses a dedicated BotFather token and accepts commands only in a private chat
from numeric Telegram user IDs listed in `.env`.

## Configure and run

On the Linux workspace host, create `.env` from `.env.example` and
`runtime.env` from `runtime.env.example`. Set the control bot token and your
personal Telegram account user ID in `.env`, and the Dhan/alert credentials in
`runtime.env`. The admin ID is the ID of your Telegram user account, not the
control bot's ID. Keep both files private; they are ignored by Git. The
listener needs no third-party Python packages.

```bash
cd /path/to/NIFTY_Terminal_Workspace
cp telegram_listener/.env.example telegram_listener/.env
cp telegram_listener/runtime.env.example telegram_listener/runtime.env
chmod 600 telegram_listener/.env telegram_listener/runtime.env
# Edit both local files on the host with their required values.
bash telegram_listener/start.sh start
bash telegram_listener/start.sh status
bash telegram_listener/start.sh stop
```

`telegram_listener/runtime.env` holds the Pullback Dhan and alert credentials.
It is ignored by Git and written with mode `0600`. The root `start_mux.sh` reads
it when starting workers. `/token <Dhan access token>` replaces both
`DHAN_TRADE_ACCESS_TOKEN` and `DHAN_DATA_ACCESS_TOKEN`. The `/token` message
stays in the private control chat, and the listener does not echo it into its
logs or confirmation reply. A running worker keeps its current environment, so
a saved token applies on the next start.

## Commands

- `/token <Dhan access token>` — save the token for both trade and data access.
- `/bot1 status` — show whether Pullback is stopped or running in paper/live mode.
- `/bot1 start` or `/bot1 start live` — start live mode.
- `/bot1 start paper` — start paper mode.
- `/bot1 stop` — stop Pullback.

Live starts and stops are refused while the local broker state is not `FLAT`.
Confirm the actual Dhan position before changing live operation.
Telegram commands invoke the existing `start_mux.sh` and `stop_mux.sh` scripts
with fixed arguments; they do not accept shell commands.

If `telegram_listener/` is next to a nested `pullbackbot/` workspace, the
launcher detects that workspace automatically.
