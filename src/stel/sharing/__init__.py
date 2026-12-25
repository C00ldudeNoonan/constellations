"""Deciding what a person shares with their group (ADR-0083, ADR-0087).

`evaluate` holds the decision, `submission` the file a share travels in,
`org_policy` how a personal project gets the group's policy, and
`cli_services/share.py` the `stel share` command. On the group's side, `intake`
checks what arrives, `group_sources` finds the records it says it used and
`landing` holds the accepted rows. Import from the modules, not from here.
"""
