# Agency — Test Specification

## Unit Tests

- **tester_check_before_resolve**
  - Scenario: Incoming from non-Tester
  - Expected: address_for never called; Action logged as refused
- **stop_switch_atomic**
  - Scenario: Stop toggled between decide and send
  - Expected: Send not executed

## Integration Contract Tests

- **channel_adapter_fake**
  - Scenario: In-memory ChannelAdapter
  - Expected: Same behaviour as Gmail adapter on the shared contract suite
- **override_becomes_decision**
  - Scenario: Owner marks an Action overridden
  - Expected: POST /v1/decisions called with source='override' and action id

## Boundary Tests

- **non_tester_refused**
  - Scenario: decide-action returns reply to a non-Tester
  - Expected: Not sent; logged refused
- **removed_tester**
  - Scenario: Tester removed mid-thread
  - Expected: Next Action refused
- **every_action_logged**
  - Scenario: 1000 synthetic incoming items
  - Expected: 1000 log rows with reasons and evidence ids

## Behavior Tests

- **autonomous_reply**
  - Scenario: Tester emails 'free Saturday?'
  - Expected: Twin replies as Owner without approval; Owner sees it in review
- **stop_all**
  - Scenario: Owner presses stop
  - Expected: No further sends until resumed
