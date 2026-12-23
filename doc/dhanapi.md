# Dhan API Notes For Live Entry

This file is a working reference for building `liveentry.py`.

## Goal

Current live code detects entry signals. The new `liveentry.py` should hook into that signal and place a real order through Dhan.

After entry is taken:

- Track only the entered option strike.
- Fetch that strike LTP using Marketfeed LTP. Dhan Marketfeed snapshot API allows up to 1000 instruments in one request with a rate limit of 1 request per second.
- Monitor fixed stop loss.
- Monitor trailing stop loss.
- Exit immediately if stop loss or trailing stop is crossed.
- Force exit open position at 15:20.

## APIs We Need

### Recommended First Version Stack

For `liveentry.py`, use this stack:

1. Order Management API for entry and exit orders.
2. Live Order Update WebSocket for fastest order status updates.
3. Order status / trade status polling as backup.
4. LTP quote API for entered strike monitoring.
5. Fund Limit or Margin Calculator before placing order.

Postback webhook is useful, but WebSocket is easier for local/live desktop use because Dhan does not send postbacks to `localhost`.

### 1. Order Management API

Use this for actual trading actions:

- Place entry order.
- Place exit order.
- Cancel pending order if needed.
- Modify pending order if needed.
- Check order details/status if webhook is delayed.

For `liveentry.py`, this is the main API.

### 2. Live Order Update / Postback Webhook

Use this to receive real-time order status updates from Dhan.

Dhan sends a `POST` request with a JSON payload to the configured Postback URL whenever order status changes.

Statuses include:

- `TRANSIT`
- `PENDING`
- `REJECTED`
- `CANCELLED`
- `TRADED`
- `EXPIRED`

Postback also comes when order is modified or partially filled.

Important:

- Postback is access-token level.
- All trades from one access token are sent to that token's webhook URL.
- This is useful for individual developers.
- Dhan will not send postback to `localhost` or `127.0.0.1`.
- For local testing, use a public tunnel like ngrok or Cloudflare Tunnel.

### 3. Market Quote / LTP API

Use this after entry is confirmed.

We only need LTP for the entered option strike.

Endpoint:

```text
POST https://api.dhan.co/v2/marketfeed/ltp
```

Dhan Marketfeed snapshot note:

- Can fetch LTP, OHLC, or market depth snapshots for multiple instruments.
- `/marketfeed/ltp` retrieves ticker/LTP data for a list of instruments.
- Up to 1000 instruments can be fetched in a single API request.
- Rate limit is 1 request per second.
- This is separate from the Option Chain API, whose rate limit is 1 request per 3 seconds because OI data updates slower.

For `liveentry.py`, use 8 seconds as our conservative live monitoring interval. Polling every 1 second is within the documented limit only if the script guarantees no more than one Marketfeed request per second.

Example monitoring logic:

- Entry price: option traded price.
- Stop loss: `entry_price - stop_loss_pts`.
- Best price: highest LTP after entry.
- Trailing starts after profit reaches configured threshold.
- Trailing exit is based on best price minus trailing gap.

### 4. Funds / Margin API

Use before placing order.

Purpose:

- Check available funds.
- Check required margin if needed.
- Avoid placing orders that will be rejected due to insufficient funds.

### 5. Trader's Control / Risk API

Optional but useful later.

Purpose:

- Manage trading risk.
- Could be used for day-level kill switch or safety checks.

### 6. Conditional Trigger API

Not needed for first version.

Reason:

- Our strategy logic will monitor LTP and place exit orders itself.
- We can add conditional trigger orders later if we want broker-side stop logic.

## Postback Payload

Dhan sends the JSON payload as a raw HTTP POST body.

Example:

```json
{
  "dhanClientId": "1000000003",
  "orderId": "112111182198",
  "correlationId": "123abc678",
  "orderStatus": "PENDING",
  "transactionType": "BUY",
  "exchangeSegment": "NSE_EQ",
  "productType": "INTRADAY",
  "orderType": "MARKET",
  "validity": "DAY",
  "tradingSymbol": "",
  "securityId": "11536",
  "quantity": 5,
  "disclosedQuantity": 0,
  "price": 0.0,
  "triggerPrice": 0.0,
  "afterMarketOrder": false,
  "boProfitValue": 0.0,
  "boStopLossValue": 0.0,
  "legName": "ENTRY_LEG",
  "createTime": "2021-11-24 13:33:03",
  "updateTime": "2021-11-24 13:33:03",
  "exchangeTime": "2021-11-24 13:33:03",
  "drvExpiryDate": null,
  "drvOptionType": null,
  "drvStrikePrice": 0.0,
  "omsErrorCode": null,
  "omsErrorDescription": null,
  "filled_qty": 1,
  "algoId": null
}
```

## Important Postback Fields

| Field | Meaning |
| --- | --- |
| `dhanClientId` | Dhan client id |
| `orderId` | Dhan order id |
| `correlationId` | Our tracking id, max 30 chars |
| `orderStatus` | Current order status |
| `transactionType` | `BUY` or `SELL` |
| `exchangeSegment` | Example: `NSE_EQ`, `NSE_FNO` |
| `productType` | Example: `INTRADAY`, `CNC`, `BO`, `CO` |
| `orderType` | `MARKET`, `LIMIT`, `STOP_LOSS`, `STOP_LOSS_MARKET` |
| `securityId` | Dhan/security master id |
| `quantity` | Ordered quantity |
| `price` | Order price |
| `triggerPrice` | Trigger price for SL orders |
| `filled_qty` | Quantity already traded |
| `omsErrorCode` | Error code if rejected |
| `omsErrorDescription` | Error text if rejected |

## Postback Setup

To set up postback:

1. Generate access token on `web.dhan.co`.
2. Enter public Postback URL in the `Postback URL` field.
3. Click `Generate`.
4. Use the generated token in live trading.

Important:

- Localhost URL will not work.
- Use a public HTTPS URL for callbacks.
- For all orders from one access token, Dhan sends updates to that token's webhook URL.

## Proposed `liveentry.py` Flow

1. Wait for signal from current live analysis.
2. Select entry strike and side.
3. Check no active position exists.
4. Check funds/margin.
5. Place market BUY order.
6. Store `correlationId`, `orderId`, side, strike, security id, quantity, and status.
7. Wait for `TRADED` status from postback or order-status polling.
8. Set entry price from average traded price/order details.
9. Start monitoring only that strike LTP using Marketfeed LTP. Use 8 seconds as our conservative polling interval, or 1 second only if the script guarantees no more than one Marketfeed request per second.
10. If LTP <= `entry_price - stop_loss_pts`, place market SELL exit.
11. Track highest LTP as `best_seen_price`.
12. If trailing is active and LTP <= trailing exit level, place market SELL exit.
13. At 15:20, force market SELL exit if position is still open.
14. Save all events to local log/db.

## Stop Loss And Trailing Logic

Current simple live strategy uses option price points.

Example:

- Entry price: `100`
- Stop loss points: `25`
- Stop loss level: `75`

Trailing example:

- Entry price: `100`
- Stop loss: `25`
- Trail start RR: `0.8`
- Trail gap RR: `0.5`
- Trail starts after `25 * 0.8 = 20` points profit.
- Trail gap is `25 * 0.5 = 12.5` points.
- If best price reaches `130`, trailing exit level is `130 - 12.5 = 117.5`.

## First Version Recommendation

For first version:

- Use Order Management API for entry and exit.
- Use Live Order Update WebSocket for order status.
- Use order-status polling as backup.
- Use LTP quote API for monitoring entered strike.
- Keep stop loss and trailing in our script.
- Force exit at 15:20.
- Do not use Conditional Trigger API yet.

## Live Order Update WebSocket

Attachment source: Live Order Update.

Use this for real-time order updates without needing a public webhook URL.

Endpoint:

```text
wss://api-order-update.dhan.co
```

Individual account authorization message:

```json
{
  "LoginReq": {
    "MsgCode": 42,
    "ClientId": "1000000001",
    "Token": "JWT"
  },
  "UserType": "SELF"
}
```

Partner authorization exists separately with `UserType` as `PARTNER` and partner secret.

Important order update fields:

| Field | Meaning |
| --- | --- |
| `Type` | Example: `order_alert` |
| `Data.OrderNo` | Dhan order id |
| `Data.CorrelationId` | Our tracking id |
| `Data.SecurityId` | Instrument security id |
| `Data.TxnType` | `B` buy or `S` sell |
| `Data.OrderType` | `MKT`, `LMT`, `SL`, `SLM` |
| `Data.Status` | Order status |
| `Data.Quantity` | Total quantity |
| `Data.TradedQty` | Executed quantity |
| `Data.RemainingQuantity` | Pending quantity |
| `Data.TradedPrice` | Last traded price |
| `Data.AvgTradedPrice` | Average traded price |
| `Data.RefLtp` | LTP at order update time |
| `Data.ReasonDescription` | Confirm/reject/cancel reason |
| `Data.Exchange` | Exchange |
| `Data.Segment` | Segment |
| `Data.LotSize` | Lot size |
| `Data.StrikePrice` | Option strike |
| `Data.ExpiryDate` | Expiry |
| `Data.OptType` | `CE` or `PE` |

For `liveentry.py`, WebSocket should mark entry filled when status becomes `TRADED` and traded quantity reaches expected quantity.

## Order Management API Details

Attachment source: Order Management API.

Base URL:

```text
https://api.dhan.co/v2
```

Main endpoints:

| Method | Endpoint | Use |
| --- | --- | --- |
| `POST` | `/orders` | Place new order |
| `PUT` | `/orders/{order-id}` | Modify pending order |
| `DELETE` | `/orders/{order-id}` | Cancel pending order |
| `POST` | `/orders/slicing` | Slice order over freeze limit |
| `GET` | `/orders` | Get today's order book |
| `GET` | `/orders/{order-id}` | Get order status by order id |
| `GET` | `/orders/external/{correlation-id}` | Get order status by our correlation id |
| `GET` | `/trades` | Get today's trade book |
| `GET` | `/trades/{order-id}` | Get trades for one order |

Note:

- Order placement, modification, and cancellation require Static IP whitelisting.
- Always set `correlationId` so status can be recovered using `/orders/external/{correlation-id}`.
- Order status can include `PART_TRADED` in order book/order status responses.

Place order request skeleton for option entry:

```json
{
  "dhanClientId": "1000000003",
  "correlationId": "LIVE_CE_001",
  "transactionType": "BUY",
  "exchangeSegment": "NSE_FNO",
  "productType": "INTRADAY",
  "orderType": "MARKET",
  "validity": "DAY",
  "securityId": "OPTION_SECURITY_ID",
  "quantity": 75,
  "disclosedQuantity": 0,
  "price": 0,
  "triggerPrice": 0,
  "afterMarketOrder": false
}
```

Expected place order response:

```json
{
  "orderId": "112111182198",
  "orderStatus": "PENDING"
}
```

For entry fill price, prefer:

1. WebSocket `AvgTradedPrice`
2. `GET /orders/{order-id}` `averageTradedPrice`
3. `GET /trades/{order-id}` weighted average

## Funds And Margin APIs

Attachment source: Funds and Margin APIs.

Use before placing an entry.

Endpoints:

| Method | Endpoint | Use |
| --- | --- | --- |
| `GET` | `/fundlimit` | Available account funds |
| `POST` | `/margincalculator` | Margin for one order |
| `POST` | `/margincalculator/multi` | Margin for multiple orders |

Fund limit response fields:

| Field | Meaning |
| --- | --- |
| `availabelBalance` | Available amount to trade |
| `sodLimit` | Start of day balance |
| `collateralAmount` | Collateral amount |
| `receiveableAmount` | Receivable amount |
| `utilizedAmount` | Used amount today |
| `blockedPayoutAmount` | Blocked payout amount |
| `withdrawableBalance` | Withdrawable balance |

Margin calculator request skeleton:

```json
{
  "dhanClientId": "1000000132",
  "exchangeSegment": "NSE_FNO",
  "transactionType": "BUY",
  "quantity": 75,
  "productType": "INTRADAY",
  "securityId": "OPTION_SECURITY_ID",
  "price": 100,
  "triggerPrice": 0
}
```

Margin response fields:

- `totalMargin`
- `spanMargin`
- `exposureMargin`
- `availableBalance`
- `variableMargin`
- `insufficientBalance`
- `brokerage`
- `leverage`

## Conditional Trigger API Details

Attachment source: Conditional Trigger API.

Endpoints:

| Method | Endpoint | Use |
| --- | --- | --- |
| `POST` | `/alerts/orders` | Place conditional trigger |
| `PUT` | `/alerts/orders/{alertId}` | Modify trigger |
| `DELETE` | `/alerts/orders/{alertId}` | Delete trigger |
| `GET` | `/alerts/orders/{alertId}` | Get trigger by id |
| `GET` | `/alerts/orders` | Get all triggers |

Important note:

- Conditional Triggers are currently supported only for Equities and Indices.
- Because our live entry is for options, do not depend on this for first version.
- Our first version should place option exits from our script using Order Management API.

Trigger condition fields include:

- `comparisonType`
- `exchangeSegment`
- `securityId`
- `indicatorName`
- `timeFrame`
- `operator`
- `comparingValue`
- `comparingIndicatorName`
- `expDate`
- `frequency`
- `userNote`

Supported timeframes mentioned in the attachment:

- `DATE`
- `ONE_MIN`
- `FIVE_MIN`
- `FIFTEEN_MIN`
- `DAY`

## Trader's Control APIs

Attachment source: Trader's Control.

Useful later for account-level safety.

Endpoints:

| Method | Endpoint | Use |
| --- | --- | --- |
| `POST` | `/killswitch?killSwitchStatus=ACTIVATE` | Activate kill switch |
| `POST` | `/killswitch?killSwitchStatus=DEACTIVATE` | Deactivate kill switch |
| `GET` | `/killswitch` | Check kill switch |
| `POST` | `/pnlExit` | Configure P&L based auto exit |
| `DELETE` | `/pnlExit` | Stop P&L based auto exit |
| `GET` | `/pnlExit` | Get P&L based exit config |

Kill switch notes:

- Activating kill switch disables trading for the current trading day.
- All positions must be closed and no pending orders should exist before activation.

P&L exit request skeleton:

```json
{
  "profitValue": "1500.00",
  "lossValue": "500.00",
  "productType": ["INTRADAY", "DELIVERY"],
  "enableKillSwitch": true
}
```

Warning:

- If `profitValue` is below current profit, P&L exit can trigger immediately.
- If `lossValue` is above current loss, P&L exit can trigger immediately.

For first `liveentry.py`, keep this optional. Later we can use it as an extra day-level safety layer.
