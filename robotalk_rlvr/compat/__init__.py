"""Extensions of RoboTalk (commit f853248) that live outside its source tree. No RoboTalk file is changed on disk.

  robots.py   two-robot teams other than 2 x PandaOmron, and the exact initial state of such a team
  harness.py  command-line arguments and episode records as functions, decision ids, inference failures
  scene.py    reproducible scene construction

Three things can only be done by replacing a name in a loaded RoboTalk / RoboCasa module. Each is limited to a `with`
block or is idempotent, and the replaced function and the reason are given where it is done:
  robots.team_session   sim_tool_executor.SimToolExecutor  (while a SimSession is built)
  robots.TeamExecutor   sim_tool_executor.TrajectoryRunner (while the executor is built)
  scene.install         Counter.get_reset_regions, numpy.random.default_rng
"""
