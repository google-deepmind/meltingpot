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

local components = require 'meltingpot.lua.levels.allelopathic_harvest.components'
local test_runner = require 'testing.test_runner'

local tests = {}

local function makeBerry(kwargs, initialState)
  local berry = components.Berry(kwargs)
  local tracker = components.GlobalBerryTracker{
      numPlayers = 1, numBerryTypes = 2,
  }
  tracker:reset()
  local object = {state = initialState}
  function object:getState() return self.state end
  function object:setState(state) self.state = state end
  object.simulation = {
      getSceneObject = function()
        return {getComponent = function() return tracker end}
      end,
  }
  berry.gameObject = object
  berry:reset()
  berry:start()
  return berry, tracker
end

function tests.defaultPrefixesIdentifyUnripeBerriesCorrectly()
  local berry = makeBerry({colorId = 1}, 'unripe_1')
  assert(berry:getUnripeState() == 'unripe_1')
  assert(berry:getRipeState() == 'ripe_1')
  assert(not berry:isRipe())
end

function tests.defaultBerryRipensAndUnripensWithConsistentCounts()
  local berry, tracker = makeBerry({colorId = 2}, 'unripe_2')
  berry:ripen()
  assert(berry.gameObject:getState() == 'ripe_2')
  assert(berry:isRipe())
  assert(tracker:getRipeBerriesPerType()(2):val() == 1)
  assert(tracker:getUnripeBerriesPerType()(2):val() == 0)
  berry:unripen()
  assert(not berry:isRipe())
  assert(tracker:getRipeBerriesPerType()(2):val() == 0)
  assert(tracker:getUnripeBerriesPerType()(2):val() == 1)
end

function tests.explicitCustomPrefixesArePreserved()
  local berry = makeBerry({
      colorId = 1, unripePrefix = 'young', ripePrefix = 'mature',
  }, 'young_1')
  assert(not berry:isRipe())
  berry:ripen()
  assert(berry.gameObject:getState() == 'mature_1')
  assert(berry:isRipe())
end

return test_runner.run(tests)
