# Vivarium

Draw a creature in the browser and watch it try to walk.

![A drawn dog running in the 3D view](docs/v2.png)

There is one brain for every body. It's a small neural net (about 70k parameters) that was never trained on the thing you just drew, and nothing is learned while you draw. It gets the body, looks at the joints and does its best. Dogs, spiders and tables work pretty well. Ostriches don't, more on that below.

The physics engine is home-made too, so there are no runtime dependencies.

You can play with it here: https://felixblan.github.io/vivarium/

## Run it yourself

You need Node 22.18 or newer, that's all.

```sh
node v2/serve.ts
```

Then open http://localhost:4321/. If the port is already taken, look at the address in the terminal.

Click on the body to add a pair of legs, or drag from it to draw your own leg, neck or tail. Move the dots to fix it. On the 3D side, click on the ground to send the creature somewhere, or click on the creature to give it a push. The body is saved in the URL, so you can send your monster to someone just by copying the link. The page itself is in French for now.

## Does it work?

Mostly. The numbers below are for bodies the brain had never seen, 10 seconds per run. If a creature falls, it counts as standing still for the rest of the run.

| Bodies | Speed | Runs with a fall | Bodies that get moving |
| --- | --- | --- | --- |
| Final test (36 bodies) | 1.53 m/s | 4% | 35 / 36 |
| Same 36, muscles getting no commands | 0.00 m/s | 61% | 0 / 36 |
| 100 random bodies | 1.90 m/s | 21% | 99 / 100 |
| Validation (16 bodies) | 1.13 m/s | 34% | 12 / 16 |

The final test set was kept aside and measured once, at the very end. The validation set was used along the way to choose between versions of the brain, so trust it a bit less. "Get moving" means more than 0.2 m/s in the requested direction.

What doesn't work:

- Two-legged bodies. The ostrich in the examples falls every single time. The giraffe (four legs, but tall) also trips now and then.
- Really weird drawings. Training bodies come from a random generator, and the further you get from what it makes, the worse it goes.
- Anything other than flat ground. There are no slopes and no obstacles.
- Big bodies: the limit is 24 joint axes and 24 parts.

The physics is also simplified. Muscles are idealised and legs always get enough strength to carry the body, so don't expect any of this to run on a real robot.

## How it works

The first version of this project had one network per creature, plus one that tried to copy them all. That last one was hopeless on new bodies. Two things made the difference this time.

First, the body changes at every episode. Training never goes through a fixed list of creatures: each 10 second run starts with a new random body, which has to follow a changing direction while getting pushed around. Learning one gait by heart is useless.

Second, a joint is described by what it does and not by its name. The network never hears about a "front left knee". For each joint axis it's told which way the tip of the limb goes if the joint turns, plus the angle, the speed, ground contact and so on. Everything is scaled by the size of the body, so it means the same thing on an ant or on a giraffe.

The network is a small Transformer with one token per joint axis and one for the whole body. 30 times per second it picks a target angle for each joint. It was trained with PPO on a laptop CPU, for 85 million simulation steps.

The simulation code is the same in training and in the browser (TypeScript, run directly by Node). Only the network exists twice, in PyTorch and in TypeScript, and a test checks that both give the same output.

## Train your own

Python 3.10+ with `numpy` and `torch`. No GPU needed, but it takes hours.

```sh
python v2/train/train.py --name test --minutes 60 --workers 8
python v2/train/export.py test v2/web/brain.json
node v2/sim/measure.ts v2/web/brain.json neufs
```

Run the first command again to continue where it stopped. The second one replaces the brain used by the page, and the third measures it on 100 random bodies (`neufs` is French for "new"). You can also give it `presets`, `bizarres` or a JSON file like `v2/data/validation.json`.

## Code

```
v2/sim/     bodies, physics, senses, training task, measuring script
v2/train/   network, PPO, export
v2/web/     drawing board, WebGL2 view, brain.json
v2/test/    tests
```

```sh
npm run v2:test
npm ci && npm run v2:check
```

The rest of the repo is the first version, with evolution, sumo fights and creatures designed by an LLM. It still runs with `npm start`, see [docs/v1.md](docs/v1.md) (in French).

MIT license.
