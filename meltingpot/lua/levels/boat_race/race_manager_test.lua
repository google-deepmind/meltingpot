--[[ Copyright 2026 DeepMind Technologies Limited.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
]]

local components = require 'meltingpot.lua.levels.boat_race.components'
local test_runner = require 'testing.test_runner'

local tests = {}

local function makeRaceManager()
  local manager = components.RaceManager{}
  local simulation = {getGameObjectsByName = function() return {} end}
  local tracker = components.GlobalRaceTracker{numPlayers = 6}
  tracker:reset()
  local object = {simulation = simulation}
  function object:setState(state) self.state = state end
  function object:getComponent(name)
    assert(name == 'GlobalRaceTracker')
    return tracker
  end
  manager.gameObject = object
  manager:reset()
  local updaters = {}
  manager:registerUpdaters{
      registerUpdater = function(self, config)
        updaters[config.state] = config.updateFn
      end,
  }
  return manager, updaters.semaphore_yellow
end

function tests.episodeResetRestartsRaceNumber()
  local manager, startRace = makeRaceManager()
  assert(manager:getRaceNumber() == 0)
  startRace()
  startRace()
  assert(manager:getRaceNumber() == 2)
  manager:reset()
  assert(manager:getRaceNumber() == 0)
  startRace()
  assert(manager:getRaceNumber() == 1)
end

function tests.raceStartsIncrementWithinEpisode()
  local manager, startRace = makeRaceManager()
  for race = 1, 8 do
    startRace()
    assert(manager:getRaceNumber() == race)
  end
end

return test_runner.run(tests)
