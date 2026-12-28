// One long-lived game program, played from Python with one exchange per choice (main-v32).
//
// The qualified learning worker and the shared-input converter are two helpers per game,
// started with it and ended with it. This helper keeps one game program for many games,
// one after another, and does both jobs: it delivers the chosen action through the same
// SDK session and screen rules, converts the next screen with converter v19's own
// conversion (leanDecision), and answers with that frame alone.
//
// The same as before: the pinned game, add-ons and sandbox; the identity checks at every
// start and load; the card-answer planner; the runtime-error check before every screen;
// the converter's checks of every screen (complete public state and menu, no hidden
// facts); the stale-action check; a failed or uncertain request ends the program for good.
// Left out, because nothing reads it in a training game: the compressed journals (the
// last requests are kept in memory and written only when something fails), a second model
// input with its digest and default action, and a processor-time request per choice.
//
// Between games the host's own reset ends the running game (finished or not) and builds a
// new simulator. The replay check (entity_speed_check) plays the same games on the old
// path in fresh programs and requires identical results.
import {createHash} from "node:crypto";
import {spawn} from "node:child_process";
import {appendFileSync,readFileSync,rmSync,writeFileSync} from "node:fs";
import path from "node:path";
import {createInterface} from "node:readline";
import {pathToFileURL} from "node:url";
import {preparePlayerProjection} from "./engine-player-projection-v3.mjs";
import {ExecutableCardAnswerPlanner} from "./engine-executable-card-answer-v1.mjs";
import {projectSelectionFlows,selectionFlowReads} from "./engine-merchant-overlay-surface-v1.mjs";
import {requireLearningSpec} from "./engine-qualified-learning-worker-v1.mjs";
import {runtimeErrors} from "./engine-native-runtime-errors-v1.mjs";
import {checkNativeEnding} from "./engine-native-ending-v1.mjs";
import {newDiagnosticNavigation} from "./engine-run-policy-v7.mjs";
import {recordInterfaceNavigation} from "./engine-interface-scopes-v4.mjs";
import {deliveredAction,leanDecision} from "./engine-shared-input-v19.mjs";

export const POOLED_CONTRACT="pooled_learning_worker_v1";
const PROJECTION="native_a8_action_lifecycle_v1";
const RECENT=40,DIAGNOSTICS=2000,SHOWN=20000;
const shown=value=>{const text=JSON.stringify(value)??"";
  return text.length>SHOWN?`${text.slice(0,SHOWN)}...`:text;};

// The game program: one JSON line per request and reply. Every line it logs is checked for
// the runtime errors that end a game as it arrives, not by reading the whole log again.
export class GameProcess {
  constructor(command,args,options) {
    this.lines=[];this.errors=[];this.waiter=null;this.messages=[];this.exited=null;
    this.child=spawn(command,args,{...options,stdio:["pipe","pipe","pipe"]});
    this.exit=new Promise(resolve=>{
      const finish=value=>{
        if(this.exited)return;
        this.exited=value;resolve(value);
        this.waiter?.reject(Error("The game program ended before its reply"));this.waiter=null;
      };
      this.child.once("error",error=>finish({code:null,signal:null,error:error.message}));
      this.child.once("exit",(code,signal)=>finish({code,signal,error:null}));
    });
    this.child.stdin.on("error",()=>{});
    createInterface({input:this.child.stdout}).on("line",line=>this.reply(line));
    createInterface({input:this.child.stderr}).on("line",line=>this.log("stderr",line));
  }
  log(stream,line) {
    const row={at:new Date().toISOString(),stream,line:String(line)};
    if(runtimeErrors([row]).length)this.errors.push(row);
    this.lines.push(row);
    if(this.lines.length>2*DIAGNOSTICS)this.lines.splice(0,this.lines.length-DIAGNOSTICS);
  }
  reply(line) {
    let value;
    try {value=JSON.parse(line);} catch {this.log("stdout",line);return;}
    if(this.waiter) {const waiter=this.waiter;this.waiter=null;waiter.resolve(value);}
    else this.messages.push(value);
  }
  next(timeoutMs) {
    if(this.messages.length)return Promise.resolve(this.messages.shift());
    if(this.exited)return Promise.reject(Error("The game program is closed"));
    if(this.waiter)return Promise.reject(Error("One request at a time"));
    return new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>{this.waiter=null;reject(Error(`The game program gave no reply in ${timeoutMs} ms`));},timeoutMs);
      this.waiter={resolve:v=>{clearTimeout(timer);resolve(v);},reject:e=>{clearTimeout(timer);reject(e);}};
    });
  }
  async request(payload,timeoutMs) {
    // A reply nobody asked for would be taken as the answer to this request.
    if(this.messages.length)throw Error("The game program sent an unexpected reply");
    if(this.exited)throw Error("The game program is closed");
    this.child.stdin.write(`${JSON.stringify(payload)}\n`);
    return this.next(timeoutMs);
  }
  async kill() {
    if(!this.exited)this.child.kill("SIGTERM");
    const timer=setTimeout(()=>this.child.kill("SIGKILL"),2000);
    const exit=await this.exit;clearTimeout(timer);
    return exit;
  }
}

export class PooledWorker {
  episodes=0;active=false;closed=false;recent=[];index=0;

  async initialize(spec) {
    requireLearningSpec(spec);
    if(this.spec || spec.boss_qualification!==PROJECTION || spec.confirmation_control!==false)
      throw Error("Require the pinned learning worker");
    this.spec=spec;
    const adapters=[spec.confirmation_adapter,spec.lifecycle_adapter];
    for(const adapter of adapters) {
      if(!adapter || !path.isAbsolute(adapter.path)
        || createHash("sha256").update(readFileSync(adapter.path)).digest("hex")!==adapter.sha256)
        throw Error("A pinned headless adapter differs");
      appendFileSync(path.join(spec.attempt,"profile-isolation.sb"),
        "(deny file-write* (subpath "+JSON.stringify(path.dirname(adapter.path))+"))\n");
    }
    this.prepared=await preparePlayerProjection(spec);
    this.child=new GameProcess("/usr/bin/sandbox-exec",
      ["-f",path.join(spec.attempt,"profile-isolation.sb"),spec.dotnet,spec.artifact],
      {cwd:spec.profile,env:{...process.env,TMPDIR:path.join(spec.profile,"tmp"),
        DOTNET_STARTUP_HOOKS:adapters.map(row=>row.path).join(path.delimiter),
        STS2_LIB:path.join(spec.candidate,"lib"),STS2_GAME_DIR:spec.game_data}});
    await this.child.next(35000);
    this.runtimeId=`native-worker-${this.child.child.pid}`;
    this.cursor=new ExecutableCardAnswerPlanner();
    const identity=await this.raw({cmd:"runtime_identity"});
    if(identity.process_id!==this.child.child.pid || identity.host_assembly_sha256!==spec.expected.artifact_sha256
      || identity.host_module_mvid!==spec.expected.artifact_mvid
      || identity.sts2_assembly_sha256!==spec.expected.runtime_sts2_sha256
      || identity.godot_stub_assembly_sha256!==spec.expected.godot_stub_sha256
      || identity.managed_runtime_version!=="9.0.7")throw Error("Native worker identity mismatch");
    const empty=await this.raw({cmd:"run_identity"});
    if(empty.active || empty.pending_host_operation || empty.action_executor_running
      || empty.confirmation_adapter_sha256!==adapters[0].sha256
      || empty.lifecycle_adapter_sha256!==adapters[1].sha256
      || empty.merchant_overlay_adapter_sha256!==adapters[1].sha256
      || empty.pending_abandon_confirmation!==false)
      throw Error("The game program did not start empty with its adapters");
    return {runtime_identity:identity,initial_identity:empty,profile:spec.profile,
      projection_identity:this.prepared.identity.report_id,projection_contract:PROJECTION,
      pooled_contract:POOLED_CONTRACT,usage:await this.usage()};
  }

  async raw(payload) {
    const planned=this.cursor.handle(payload);
    if(planned) {
      if(planned.local) {this.remember(payload,planned.response);return planned.response;}
      payload=planned.native;
    }
    if(payload.cmd==="start_run" || payload.cmd==="reset_run")payload={...payload,
      character:"Ironclad",ascension:8,content_policy:this.spec.content_policy};
    let response;
    try {response=await this.child.request(payload,15000);}
    catch(error) {this.remember(payload,{type:"no_reply",message:error.message});throw error;}
    this.remember(payload,response);
    if(response.type==="error") {
      this.nativeError=`Native ${payload.action??payload.cmd}: ${response.message}`;
      throw Error(this.nativeError);
    }
    return this.cursor.observe(response);
  }
  remember(request,response) {
    this.recent.push([request,response]);
    if(this.recent.length>2*RECENT)this.recent.splice(0,this.recent.length-RECENT);
  }

  // A new game: a normal start, or a load of the room-entry save (saveJson).
  async begin(seed,saveJson=null) {
    if(this.closed || this.active || !/^[A-Z0-9]+$/u.test(seed))
      throw Error("End the running game before a new canonical start");
    if(saveJson!==null && this.episodes===0) {
      // A load skips what a normal start installs (the benchmark profile and the crystal
      // grid screen), so a new program starts one run normally and leaves it unplayed.
      this.cursor=new ExecutableCardAnswerPlanner();
      await this.raw({cmd:"start_run",seed,lang:"en"});
      this.episodes=1;
    }
    const reset=this.episodes>0;
    this.active=true;
    this.cursor=new ExecutableCardAnswerPlanner();
    this.navigation=newDiagnosticNavigation();
    this.index=0;this.frame=null;this.snapshot=null;this.seen=null;
    const start=saveJson===null?request=>this.raw(request)
      :()=>this.raw({cmd:"load_save",json:saveJson,reset});
    let pending=true;
    this.session=new this.prepared.module.ManagedPlayerEnvironmentSession({
      process:{request:request=>{
        if(!pending)return this.raw(request);
        pending=false;
        return start(request);
      }},character:"Ironclad",ascension:8,runtimeInstanceId:this.runtimeId,
      environmentFingerprint:this.spec.environment_fingerprint,
      surfaceProjector:projectSelectionFlows,readProjector:selectionFlowReads,
      validateSdk:this.spec.validate_sdk===true});
    this.episodes++;
    this.snapshot=await this.session.mount({seed,reset,timeoutMs:15000});
    const identity=await this.raw({cmd:"run_identity"}),loaded=saveJson!==null;
    if(!identity.active || identity.seed!==seed || identity.ascension!==8
      || identity.content_policy!==(loaded?"serialized_native":this.spec.content_policy)
      || identity.native_unlock_run_count!==999999999
      || (!loaded && identity.started_with_neow!==true)
      || identity.native_game_over || identity.native_player_dead
      || identity.pending_abandon_confirmation!==false || identity.native_abandoned!==false)
      throw Error("Native start has the wrong profile, seed or ending state");
    return this.observe();
  }

  observe(extra={}) {
    this.check();
    // The converter used to receive the screen as JSON text; the same round trip here gives
    // it exactly the same values, and nothing it does can reach the session's own copy.
    const {snapshot,reads}=JSON.parse(JSON.stringify({snapshot:this.snapshot,
      reads:this.snapshot.reads.map(row=>this.session.read({
        readId:row.read_id,expectedSnapshotId:this.snapshot.snapshot_id}))}));
    if(snapshot.session?.runtime_instance_id!==this.runtimeId)throw Error("A screen of another program");
    this.frame=leanDecision(snapshot,reads,this.navigation);
    this.seen=snapshot;
    return {snapshot:{snapshot_id:snapshot.snapshot_id},frame:this.frame,index:this.index,...extra};
  }
  check() {
    if(this.child.errors.length)throw Error(`Native runtime error: ${this.child.errors[0].line}`);
  }

  async step(request) {
    const snapshot=this.seen,frame=this.frame;
    const chosen=frame?.actions.findIndex(row=>row.raw_index===request.action_index)??-1;
    if(!this.active || !frame || frame.terminal || request.snapshot_id!==snapshot.snapshot_id
      || !Number.isSafeInteger(request.action_index) || chosen<0)
      throw Error("Stale or unadvertised worker action");
    const action=deliveredAction(frame,{binding_id:frame.binding_id,action_index:chosen},snapshot);
    const local=this.cursor.active!==null && action.verb==="select";
    const receipt=await this.session.submit({requestId:`worker-${this.episodes}-${this.index}`,
      expectedSnapshotId:snapshot.snapshot_id,boundActionId:action.bound_action_id,timeoutMs:15000});
    if(receipt.delivery!=="delivered" || !receipt.successor)
      throw Error(this.nativeError??`Uncertain worker delivery: ${receipt.reason_code??receipt.delivery}`);
    recordInterfaceNavigation(this.navigation,snapshot,action,{binding_id:frame.binding_id,
      delivery:"delivered",bound_action_id:action.bound_action_id,
      runtime_instance_id:frame.observation.runtime_instance_id,
      before_snapshot_id:snapshot.snapshot_id,successor_snapshot_id:receipt.successor.snapshot_id});
    this.snapshot=receipt.successor;this.index++;
    return this.observe({delivery_domain:local?"local_answer_factor":"native"});
  }

  async save() {
    if(!this.active || this.frame?.terminal)throw Error("Save only a running game");
    const file=path.join(this.spec.profile,"continue.save");
    const result=await this.raw({cmd:"write_continue_save",path:file,preserve_current_room:true});
    if(result.success!==true)throw Error("Native continue save failed");
    const save_json=readFileSync(file,"utf8");
    rmSync(file);
    return {save_json};
  }
  async ending() {
    if(!this.frame?.terminal)throw Error("Cannot label an unfinished game");
    const identity=await this.raw({cmd:"run_identity"});
    return {native_ending_evidence_agrees:checkNativeEnding(
      {status:"candidate_terminal",victory:this.frame.ending.victory},identity),
      private_final_identity:identity};
  }
  async usage() {
    const native=await this.raw({cmd:"process_metrics"}),node=process.cpuUsage();
    if(!Number.isFinite(native.cpu_total_ms) || native.cpu_total_ms<0)throw Error("Missing native CPU accounting");
    return {native_cpu_seconds:native.cpu_total_ms/1000,node_cpu_seconds:(node.user+node.system)/1e6,
      native_resident_bytes:native.working_set_bytes};
  }
  // This game is over for the player; the next begin() resets the program.
  async finish() {
    if(!this.active)throw Error("No game to finish");
    const usage=await this.usage();
    this.check();
    this.active=false;this.session=null;this.snapshot=null;this.seen=null;this.frame=null;
    return {episodes:this.episodes,usage};
  }
  async close() {
    this.closed=true;
    await this.raw({cmd:"quit"});
    const exit=await this.child.exit;
    this.write();
    if(exit.code!==0 || exit.signal!==null || this.child.errors.length)
      throw Error("Native worker exit/runtime error");
    return {exit,clean_exit:true,runtime_errors:[],episodes:this.episodes};
  }
  write(error=null) {
    if(this.written)return;
    this.written=true;
    writeFileSync(path.join(this.spec.attempt,"diagnostics.json"),JSON.stringify(this.child?.lines??[]));
    if(error!==null)writeFileSync(path.join(this.spec.attempt,"last-requests.json"),
      JSON.stringify({error,episodes:this.episodes,index:this.index,
        recent:this.recent.map(([request,response])=>({request:shown(request),response:shown(response)}))}));
  }
  async stop() {
    if(!this.child || this.stopped)return;
    this.stopped=true;
    const exit=await this.child.kill();
    writeFileSync(path.join(this.spec.attempt,"native-process-stop.json"),
      JSON.stringify({process_id:this.child.child.pid,exit}));
  }
}

const COMMANDS={initialize:(w,r)=>w.initialize(r.spec),mount:(w,r)=>w.begin(r.seed),
  load:(w,r)=>{if(typeof r.save_json!=="string")throw Error("Missing the save to load");
    return w.begin(r.seed,r.save_json);},
  step:(w,r)=>w.step(r),save:w=>w.save(),ending:w=>w.ending(),finish:w=>w.finish(),close:w=>w.close()};

if(process.argv[1] && import.meta.url===pathToFileURL(path.resolve(process.argv[1])).href) {
  const worker=new PooledWorker();
  try {
    for await(const line of createInterface({input:process.stdin,crlfDelay:Infinity})) {
      let request;
      try {
        request=JSON.parse(line);
        if(!Object.hasOwn(COMMANDS,request.command))throw Error("Undeclared pooled worker operation");
        const value=await COMMANDS[request.command](worker,request);
        process.stdout.write(`${JSON.stringify({request_id:request.request_id,ok:true,value})}\n`);
        if(request.command==="close") {process.stdin.destroy();break;}
      } catch(error) {
        if(worker.spec)worker.write(error.message);
        process.stdout.write(`${JSON.stringify({request_id:request?.request_id,ok:false,error:error.message})}\n`);
        // Never retry an uncertain request or play on in a program that failed.
        process.exitCode=1;break;
      }
    }
  } finally {await worker.stop();}
}
