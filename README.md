# TsunamiSimEnv: work the Pacific Tsunami Warning Center desk

An [AgentEnv](https://www.agentenvframework.com) environment. The agent is the PTWC duty scientist: real earthquakes,
real DART buoys and real tide gauges arrive on their real timeline on a frozen virtual clock, and the agent issues
tsunami threat levels per coast. A deterministic verifier scores every zone and minute against what real tide gauges
recorded. Work in progress (V1); see `docs/CONTRACT-v1.md`.
