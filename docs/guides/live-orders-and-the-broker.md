# Live Orders and the Broker



A live deployment sends real orders to a broker, and the connection to a broker can fail at any moment. This guide tells you what Cadlag does then, what it asks of you, and what each refusal means. It is about `live` deployments. A paper deployment sends nothing to a broker.

The Python blocks run in one session from top to bottom, against your own server. `CADLAG_BASE_URL` holds its address, such as `http://127.0.0.1:8000`. They only read, except the one that resumes the session you choose.

```python
import os

from cadlag_sdk import CadlagClient

client = CadlagClient(base_url=os.environ["CADLAG_BASE_URL"])
```

## 1. When the broker does not answer

Cadlag saves a live order before it sends it, with the status `PENDING`. So an order is never at the broker without a record of it here.

Sometimes a send gets no usable answer: the connection drops, or the broker takes too long. The order may or may not have arrived. Cadlag never sends it again. It asks the broker about that order at once and then every 5 seconds, and the session sends nothing else meanwhile. The order ends in one of three ways:

- **The broker has it.** The order takes the broker's order ID and status, and the session trades on.
- **The broker does not have it.** After the wait, the order becomes `REJECTED`, with the reason `not received by the broker`, and the session trades on.
- **The broker cannot be asked.** After the wait, the order becomes `UNRESOLVED`, and Cadlag pauses the session.

The wait is three times the broker's `timeout` setting, or 30 seconds for a broker without one.

A server that stops between the save and the answer leaves the order `PENDING`. The next start asks the broker about it before it recovers the session. That start can take a few minutes longer.

## 2. A session paused by an unresolved order

The session's `status_reason` names the order. This lists your paused live sessions, with each order that is unresolved. A session that you paused yourself is in the list too, and its reason is `None`:

```python
for session in client.live.list_sessions(status="PAUSED", mode="live"):
    print(session.id, session.status_reason)
    for order in client.live.get_orders(session.id):
        if order.status == "UNRESOLVED":
            print("unresolved", order.client_order_id, order.symbol, order.direction, order.quantity)
```

You do not need to find out about the order yourself. Restore the connection to the broker. Then copy the ID of the session you want to trade again from the list, and resume that one session. The resume asks the broker again. While the broker cannot answer, it is refused with 409, names the order and leaves the session paused:

```python
from cadlag_sdk.client.exceptions import ConflictError

session_id = "the session ID"

try:
    resumed = client.live.resume(session_id)
    print(resumed.id, resumed.status)
except ConflictError as exc:
    print("still paused:", exc)
```

> **Resume sessions one at a time.** A loop over every paused session also restarts the ones you paused on purpose, and they trade again at once.

A stop, the removal of a chain, the close-positions action and a restart ask the broker again too. The first three are refused in the same way while the order stays unresolved. When the order is still unresolved at a restart, the session comes back paused.

**An order the broker can never be asked about** keeps its session paused, for example when two orders at the broker carry its ID. Cancel the order and close the position by hand at the broker. No action in Cadlag ends that session in this release.

**An order of a session that you removed** can refuse a stop of the deployment. The refusal says `Try again once it is resolved`, but only a restart asks about the order of a removed session. Restart the server, then stop the deployment again.

## 3. Orders cancelled or expired at the broker

You can cancel an order in your broker's terminal, and an order can expire there. Cadlag notices within about a minute. It records the order as `CANCELLED` or `EXPIRED`, with any part that filled first, and the session trades on. A restart accepts such an order as well.

## 4. The 60-second check

Every 60 seconds Cadlag compares each broker with its own records. Two things pause sessions:

- **A different position.** The broker holds another quantity on a symbol than your live sessions together. The cause can be a trade you made by hand on that symbol, a deal that Cadlag missed, or an order that arrived late. Every live session on that symbol pauses.
- **Another account.** The broker is on another account than the one a session recorded when it started. That session pauses. When the broker's settings name an account (section 6) and the broker is on another one, all live sessions of that broker pause.

A pause closes nothing and sends nothing. Your positions and orders stay at the broker. The session's `status_reason` says what the check found:

```text
the broker's net position on … is … on account …, and the sessions' total is …
the broker is on account …, and the session recorded …
the broker is on account …, not the declared account …
```

Remove the cause: bring the position at the broker and the sessions' total together, or connect the broker to the right account. Then resume each session that the check paused. A resume is refused while the cause remains, and the reason stays. A resume that succeeds clears it.

> **Do not trade by hand on a symbol that a live session trades, in the same account.** Cadlag cannot tell your trade from a fault, so it pauses the sessions.

Troubleshooting lists every reason for [a session the platform paused](troubleshooting.md#a-session-the-platform-paused), and what to do about [a session in `ERROR` after a restart](troubleshooting.md#a-session-in-error-after-a-restart).

## 5. Overnight financing

A broker can charge you for holding a position overnight. MT5 calls this the swap. Cadlag saves it on the live fill as `financing_fee`, beside the `commission`:

```python
for session in client.live.list_sessions(mode="live"):
    for fill in client.live.get_fills(session.id):
        print(fill.fill_id, "commission", fill.commission, "financing", fill.financing_fee)
```

A positive amount is a charge, and a negative one is money the broker paid you. Both count in the session's cash and in the result of the trade.

A backtest and a paper deployment charge no financing. For a strategy that holds positions overnight, expect the live result to differ from them by this amount.

## 6. Say which account you mean to trade

Cadlag knows three kinds of account:

| Kind | What it is |
|---|---|
| `demo` | A broker's practice account. An MT5 demo account and an MT5 contest account are both `demo`. |
| `real` | Real money. An account whose broker does not say what kind it is counts as real too. |
| `simulated` | Phantom, the simulated broker inside Cadlag. |

A live deployment on a `demo` or `simulated` account needs no setting. **A live deployment on real money needs two**, in the broker's section of `platform.yaml`. They keep a terminal that is logged in to the wrong account from trading your money:

```yaml
brokers:
  mt5:
    account_environment: real
    expected_account_id: "12345678"
```

- `account_environment` is the kind of account you mean to trade.
- `expected_account_id` is the account's ID, which is the login for MT5. Write it in quotes.

Restart the server after a change. You can set either key for a `demo` account too, and each one you set is checked: at a live start, when a chain is added, and at a restart. When the account differs at a restart, the deployment and its sessions go to `ERROR`, and your positions stay at the broker. A live start or an added chain is refused, and nothing starts:

```text
the broker's account is not the one its configuration declares: account_environment is … and the broker reports …
the broker's account is not the one its configuration declares: expected_account_id is … and the broker reports …
```

Without both keys, a live start on real money is refused as well:

```text
broker account … counts as real money (the broker reports its kind as …); to trade it, set both account_environment and expected_account_id in the broker's section of platform.yaml, and restart
```

A session that already traded real money before you set the keys is not stopped. After a restart it trades on, and the server log carries the alert `account_environment_undeclared`. Set both keys.

## 7. What the broker said about an order

Each order you read has `broker_metadata`, which holds facts from the broker, or `None`. For a rejected order it holds the reason under `rejection`:

```python
for session in client.live.list_sessions(mode="live"):
    for order in client.live.get_orders(session.id):
        if order.status == "REJECTED":
            print(order.client_order_id, (order.broker_metadata or {}).get("rejection"))
```

`not received by the broker` is Cadlag's own text, for the case of section 1. Any other text comes from the broker, or from the check before the send.

`broker_metadata` replaces the order's earlier `magic_number` field. A number that an order had is now `broker_metadata["magic_number"]`.

## 8. Upgrading an instance of an earlier release

**Back up first.** The upgrade is tested, but Cadlag does not promise that it keeps your data. Follow [the upgrade steps in the ML trading guide](ml-trading-development-and-deployment.md#upgrade-from-an-earlier-release).

Your old orders and fills stay readable:

- Fills keep the values they were saved with, so a session's cash is the same after the upgrade.
- An old `magic_number` moves into `broker_metadata`.
- Orders with IDs in the older form, and the `orders.parquet` and `fills.parquet` files of old backtests, still read.

## 9. A removed chain that left a position

This needs Cadlag Pro, where you can remove one chain from a running deployment. In rare cases an order of the removed chain reaches the broker late and fills. The broker then holds a position that no running session owns. The 60-second check pauses the other sessions on that symbol, and a resume is refused while the difference remains. Cadlag has no action that closes this position by itself. Do this, in this order:

1. Check the symbol's position at the broker.
2. Stop the deployment. The stop closes what its sessions hold.
3. Only now, close what is left on the symbol by hand at the broker.
4. Check the symbol's position at the broker again.

> **Do not close it by hand while the deployment runs.** The removed chain's records still count the position. The next restart then sets the deployment to `ERROR`, and the close-positions action on its sessions can record a position as closed while it is still open at the broker.

If that has happened, check the symbol's position at the broker before and after each close-positions call. Close what is left by hand, then stop the deployment.

## 10. Every refusal and alert

A refusal changes no position, except that a stop, a removal or a close-positions call may already have closed a part. In the messages, `…` stands for a value.

| You asked for | Status | Message |
|---|---|---|
| A live start, or a chain added | 422 | `the broker's account is not the one its configuration declares: …` |
| A live start, or a chain added | 422 | `broker account … counts as real money (the broker reports its kind as …); to trade it, set both account_environment and expected_account_id in the broker's section of platform.yaml, and restart` |
| A chain added | 409 | `cannot add a live chain: the broker is on account …, and session … of the deployment recorded account …; bring the broker back to that account, or start a new deployment` |
| A chain added | 409 | `cannot add a live chain on symbol=…: …. Try again.` |
| A resume | 409 | `cannot resume session …: order … is unresolved: …; retry the resume` |
| A resume | 409 | `cannot resume session …: the broker account holds a net … on symbol=… and the sessions hold …; retry once they agree` |
| A resume | 409 | `cannot resume session …: another session on symbol=… is sending an order or being closed out. Try again.` |
| A resume | 409 | `cannot resume session …: the broker's … could not be read: …` |
| A resume | 409 | `cannot resume session …: the new deals of session … could not be read: …` |
| A resume | 409 | `cannot resume session …: how … ended could not be read: …` |
| A resume | 409 | `cannot resume session …: how … ended could not be saved: …. Try again.` |
| A resume | 409 | `cannot resume session …: … changed while it was read. Try again.` |
| A resume | 409 | `cannot resume session …: …. Try again.` |
| A resume, a stop or a removal | 409 | `cannot …: the broker is on account …, and …; retry once the broker is back on the recorded account` |
| A resume, a stop or a removal | 409 | `cannot …: the broker's account could not be read for …: …. Try again.` |
| A resume, a stop or a removal | 409 | `cannot …: the broker reports no account identity to compare for …. Try again.` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: order … is unresolved: …; retry the close-out` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: the broker accepted the cancel of order … but still lists it. Try again.` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: the broker lists more than one order under order …; cancel them at the broker and retry the close-out` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: closing order … was not sent because another order appeared: …` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: order … of session … has no known result yet. It was left alone. Try again once it is resolved…` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: order … of session … is no longer listed at the broker, and its result is not recorded yet. It was left alone. Try again…` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: order … of session … changed while the account was read. It was left alone. Try again.` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: order … of session … reached the broker late. It was left alone. Try again. If it still waits at the broker, cancel it there first…` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: order … is unresolved and the broker lists it; retry` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: the book still holds a working order: the broker no longer lists order … (…), and how it ended could not be recorded: …; retry the close-out` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: the broker no longer lists order … (…); … and deals for … are recorded after … seconds; retry the close-out` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: the broker filled order … of another session of the deployment, and its deal is not recorded yet; retry the close-out` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: a later check found a fill of order …, so this session holds a position again. Try again.` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: the closing order could not be saved: …` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: closing order … was not sent, and that could not be saved: …. Try again.` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: the external close was not saved, and nothing of it is recorded. Try again.` |
| A stop, a removal or close-positions | 409 | `cannot close out session … on …: the database did not confirm a saved change of session …, so nothing more was sent. Try again.` |

In the SDK, a 422 raises `ValidationError` and a 409 raises `ConflictError`.

The server writes these alerts to its log:

| Alert | What happened |
|---|---|
| `order_unresolved` | An order's outcome is not known. Its session is paused (section 2). |
| `reconciliation_drift` | The broker's position differs from the sessions' total. The symbol's sessions are paused (section 4). |
| `broker_account_changed` | The broker is on another account. The sessions concerned are paused (section 4). |
| `account_environment_undeclared` | A session trades real money and the two account keys are not both set (section 6). |
| `session_account_recorded` | A session had no broker account on record. A restart recorded the present one, and the session trades on. |
