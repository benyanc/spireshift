// The qualified learning worker, plus two requests for starting side games from saves
// (entity_save_start): "save" writes the running game to the game's own continue save, and
// "load" starts this fresh process's game from such a save instead of a normal start.
// Python turns a save taken on the map into the save the game itself writes on entering the
// chosen room; a loaded game is then checked screen by screen against the recorded game.
// Loading in a fresh process skips what only a normal start installs: the benchmark
// profile (cosmetic in a run: unlocks travel with the save) and the crystal grid screen.
// A crystal grid after a load fails loudly; that side game then plays again in full.
import {createInterface} from "node:readline";
import {readFileSync} from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {QualifiedLearningWorker} from "./engine-qualified-learning-worker-v1.mjs";

const IDENTITY_ERROR="Native start has the wrong profile, seed or ending state";

export class SavingLearningWorker extends QualifiedLearningWorker {
  saves=0;
  async raw(request) {
    if(request.cmd==="start_run" && this.loadJson!==undefined) {
      const json=this.loadJson;
      this.loadJson=undefined;
      return super.raw({cmd:"load_save",json});
    }
    return super.raw(request);
  }
  async save() {
    if(!this.session || this.facts?.terminal)throw Error("Save only a running game");
    const file=path.join(this.spec.profile,`continue-${++this.saves}.save`);
    const result=await this.raw({cmd:"write_continue_save",path:file,preserve_current_room:true});
    if(result.success!==true)throw Error("Native continue save failed");
    return {save_json:readFileSync(file,"utf8")};
  }
  async load(seed,json) {
    if(this.episodes!==0 || typeof json!=="string")throw Error("Load one save in a fresh native process");
    // mount's normal-start check also requires a run started with Neow and the normal
    // content policy, which a loaded run does not report; every other fact is checked below.
    this.loadJson=json;
    try {
      await this.mount(seed);
      throw Error("A loaded run passed the normal-start check");
    } catch(error) {
      if(!this.session || this.episodes!==0 || error.message!==IDENTITY_ERROR)throw error;
    } finally {this.loadJson=undefined;}
    const identity=await this.raw({cmd:"run_identity"});
    if(!identity.active || identity.seed!==seed || identity.ascension!==8
       // A run loaded from a save reports its content as serialized with it.
       || identity.content_policy!=="serialized_native"
       || identity.native_unlock_run_count!==999999999
       || identity.native_game_over || identity.native_player_dead
       || identity.pending_abandon_confirmation!==false || identity.native_abandoned!==false)
      throw Error("Loaded run has the wrong profile, seed or ending state");
    this.episodes++;
    return {...await this.observe(),private_start_identity:identity,loaded:true,
      native_process_id:this.child.pid,episode:this.episodes,reset:false};
  }
}

if(process.argv[1] && import.meta.url===pathToFileURL(path.resolve(process.argv[1])).href) {
  const worker=new SavingLearningWorker();
  try {
    for await(const line of createInterface({input:process.stdin,crlfDelay:Infinity})) {
      let request;
      try {
        request=JSON.parse(line);
        let value;
        if(request.command==="initialize")value=await worker.initialize(request.spec);
        else if(request.command==="mount")value=await worker.mount(request.seed);
        else if(request.command==="step")value=await worker.step(request);
        else if(request.command==="save")value=await worker.save();
        else if(request.command==="load")value=await worker.load(request.seed,request.save_json);
        else if(request.command==="ending")value=await worker.ending();
        else if(request.command==="close")value=await worker.close();
        else throw Error("Only learning, save and load requests are supported");
        console.log(JSON.stringify({request_id:request.request_id,ok:true,value}));
        if(request.command==="close") {process.stdin.destroy();break;}
      } catch(error) {
        console.log(JSON.stringify({request_id:request?.request_id,ok:false,error:error.message}));
        process.exitCode=1;break;
      }
    }
  } finally {if(worker.child && !worker.closed)await worker.stop();}
}
