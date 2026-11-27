"""BlueFlatWrapperV2 — extends BlueFlatWrapper with a *last observed* malware flag.

Background
----------
ExploitRemoteService ALWAYS drops a file (cmd.exe / cmd.sh) with density=0.9
and signed=False on the target host — including the 5% of exploits that fire
no process_creation event (the "silent 5%").

PrivilegeEscalate ALWAYS drops escalate.exe / escalate.sh with the same
attributes and fires NO events.

Neither green agent actions nor PhishingEmail drop high-density files, so
the malfile flag has zero false positives.

Remove NOW clears malware files (density>=0.9 unsigned) as well as killing
suspicious processes. Root sessions survive Remove. A malfile flag with no
proc/conn events is the PrivilegeEscalate signature (root session) and should
trigger Restore rather than Remove.
Only Restore resets host.files to the scenario-start originals (full reimage).

Observation format
------------------
This wrapper appends a malfile section AFTER the standard BlueFlatWrapper obs:

  obs[:base_len]   identical to BlueFlatWrapper output
                     [phase(1)] [subnet_blocks...] [messages(32)]
  obs[base_len:]   malfile flags — one bit per actual host, in the same
                     subnet/host order as the proc/conn flags in the base obs.

The appended flag count equals the number of actual hosts.
The base observation uses fixed-width 59-feature subnet blocks (9+9+9+16+16)
plus phase and message features. The flag has no 'unknown' value.
"""
from __future__ import annotations

import numpy as np

from CybORG.Agents.Wrappers.BlueFlatWrapper import BlueFlatWrapper
from CybORG.Agents.Wrappers.observed_malware import ObservedMalware


class BlueFlatWrapperV2(BlueFlatWrapper):
    """BlueFlatWrapper extended with per-host malicious-file detection.

    Drop-in replacement for BlueFlatWrapper.  All existing behaviour is
    preserved; the only difference is that each observation vector has
    ``sum(n_hosts_i)`` extra float32 bits appended at the end.

    A malfile bit is 1.0 only if this blue agent has previously
    observed a suspicious file via a completed Analyse action and no later
    successful Remove, Restore, or clean Analyse cleared that evidence.
    """

    # -- Agent-observed evidence ----------------------------------------------

    def __init__(self, env, *args, **kwargs):
        # Initialized before super().__init__ because an upstream wrapper may
        # build observations in its constructor.
        self._observed_malware = {}
        super().__init__(env, *args, **kwargs)

    def reset(self, *args, **kwargs):
        self._observed_malware = {}
        return super().reset(*args, **kwargs)

    def observation_change(self, agent_name: str, observation: dict) -> np.ndarray:
        """Append *last observed* malware flags; never inspect host.files."""
        evidence = self._observed_malware.setdefault(agent_name, ObservedMalware())
        # Only a completed Analyse can reveal file details. Successful
        # Remove/Restore clears the last-known positive after remediation.
        evidence.update(observation)
        base_obs = super().observation_change(agent_name, observation)

        flags = []
        for subnet in self.subnets(agent_name):
            for hostname in self._cached_subnet_hosts.get(subnet, []):
                flags.append(float(hostname in evidence.positive_hosts))

        if not flags:
            return base_obs
        return np.concatenate([base_obs, np.asarray(flags, dtype=np.float32)])
