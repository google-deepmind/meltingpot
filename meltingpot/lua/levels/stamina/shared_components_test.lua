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

local components = require 'meltingpot.lua.levels.stamina.shared_components'
local test_runner = require 'testing.test_runner'

local tests = {}

local function makeStamina(rate)
  local stamina = components.Stamina{
      maxStamina = 10,
      amountInvisible = 2,
      amountGreen = 3,
      amountYellow = 3,
      amountRed = 3,
      classConfig = {
          name = 'test',
          greenFreezeTime = 0,
          yellowFreezeTime = 0,
          redFreezeTime = 0,
          decrementRate = rate,
      },
      costlyActions = {'move'},
  }
  local actions = {move = 1}
  local avatar = {
      getVolatileData = function() return {actions = actions} end,
  }
  stamina.gameObject = {
      getComponent = function() return avatar end,
  }
  stamina:reset()
  local updaters = {}
  stamina:registerUpdaters{
      registerUpdater = function(self, config)
        updaters[config.priority] = config.updateFn
      end,
  }
  return stamina, updaters[4], actions
end

function tests.fractionalRateAccumulatesAcrossCostlyActions()
  local stamina, update = makeStamina(0.4)
  local expected = {10, 10, 9, 9, 8, 8, 8, 7, 7, 6}
  for _, value in ipairs(expected) do
    update()
    assert(stamina:getValue() == value,
           'Expected ' .. value .. ', got ' .. stamina:getValue())
  end
end

function tests.otherFractionalRatesKeepCumulativeCost()
  for _, rate in ipairs({0.3, 0.6, 0.75}) do
    local stamina, update = makeStamina(rate)
    for step = 1, 10 do
      update()
      assert(stamina:getValue() == 10 - math.floor(step * rate))
    end
  end
end

function tests.integerReciprocalRatesKeepExistingCadence()
  for _, rate in ipairs({0.5, 1.0}) do
    local stamina, update = makeStamina(rate)
    for step = 1, 10 do
      update()
      assert(stamina:getValue() == 10 - math.floor(step * rate))
    end
  end
end

function tests.resetClearsFractionalProgressAndRestDoesNotCharge()
  local stamina, update, actions = makeStamina(0.4)
  update()
  update()
  stamina:reset()
  update()
  assert(stamina:getValue() == 10)
  actions.move = 0
  update()
  assert(stamina:getValue() == 10)
  actions.move = 1
  update()
  assert(stamina:getValue() == 10)
  update()
  assert(stamina:getValue() == 9)
end

return test_runner.run(tests)
