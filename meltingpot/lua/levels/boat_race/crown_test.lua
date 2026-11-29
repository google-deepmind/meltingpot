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

local function makeOverlay()
  local overlay = {state = 'crownOff'}
  function overlay:getState() return self.state end
  function overlay:setState(state) self.state = state end
  return overlay
end

local function makeCrown()
  local crown = components.Crown{
      turnOnThreshold = 0.6, turnOffThreshold = 0.3,
      alpha = 0.5, beta = 0,
  }
  local avatar = {overlay = makeOverlay()}
  function avatar:getIndex() return 1 end
  function avatar:getAllConnectedObjectsWithNamedComponent(name)
    assert(name == 'AvatarConnector')
    return {self.overlay}
  end
  crown.gameObject = {getComponent = function() return avatar end}
  crown:start()
  return crown, avatar
end

local function resetEpisode(crown, avatar)
  -- Match GameObject's optional component reset hook and next start.
  if crown.reset then crown:reset() end
  avatar.overlay = makeOverlay()
  crown:start()
end

function tests.newEpisodeDoesNotRetainRowingHistory()
  local crown, avatar = makeCrown()
  crown:recordAction('row')
  crown:recordAction('row')
  crown:recordAction('flail')
  assert(crown._num_rows == 2 and crown._num_flails == 1)
  assert(crown._mean > 0)
  resetEpisode(crown, avatar)
  assert(crown._num_rows == 0 and crown._num_flails == 0)
  assert(crown._num_actions == 0 and crown._mean == 0)
  crown:recordAction('row')
  assert(crown._num_rows == 1 and crown._mean == 0.5)
end

function tests.newEpisodeReacquiresItsCrownOverlay()
  local crown, avatar = makeCrown()
  local oldOverlay = avatar.overlay
  crown:recordAction('row')
  crown:recordAction('row')
  crown:update()
  assert(oldOverlay.state == 'crownOn')
  resetEpisode(crown, avatar)
  crown:recordAction('row')
  crown:recordAction('row')
  crown:update()
  assert(avatar.overlay.state == 'crownOn',
         'Updates must use the current episode overlay')
  assert(crown._crown == avatar.overlay)
end

function tests.normalThresholdTransitionsAreUnchanged()
  local crown, avatar = makeCrown()
  crown:recordAction('row')
  crown:update()
  assert(avatar.overlay.state == 'crownOff')
  crown:recordAction('row')
  crown:update()
  assert(avatar.overlay.state == 'crownOn')
  crown:recordAction('flail')
  crown:recordAction('flail')
  crown:update()
  assert(avatar.overlay.state == 'crownOff')
end

return test_runner.run(tests)
