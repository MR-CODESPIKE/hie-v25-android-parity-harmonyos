#include "napi/native_api.h"
#include "hie.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace {
struct CropBox { hie_crop* p; };
struct AsrBox { hie_asr* p; };
struct TtsBox { hie_tts* p; };
struct LlmBox { hie_llm* p; };
napi_value str(napi_env e,const char* s){ napi_value v; napi_create_string_utf8(e,s?s:"",NAPI_AUTO_LENGTH,&v); return v; }
bool getstr(napi_env e,napi_value v,std::string& s){ size_t n=0; if(napi_get_value_string_utf8(e,v,nullptr,0,&n)!=napi_ok)return false; s.resize(n+1); size_t w=0; if(napi_get_value_string_utf8(e,v,s.data(),n+1,&w)!=napi_ok)return false; s.resize(w); return true; }
int32_t geti(napi_env e,napi_value v,int32_t d){int32_t x=d; napi_get_value_int32(e,v,&x); return x;}
void fcrop(napi_env,void*p,void*){auto*b=(CropBox*)p;if(b){if(b->p)hie_crop_close(b->p);delete b;}}
void fasr(napi_env,void*p,void*){auto*b=(AsrBox*)p;if(b){if(b->p)hie_asr_close(b->p);delete b;}}
void ftts(napi_env,void*p,void*){auto*b=(TtsBox*)p;if(b){if(b->p)hie_tts_close(b->p);delete b;}}
void fllm(napi_env,void*p,void*){auto*b=(LlmBox*)p;if(b){if(b->p)hie_llm_close(b->p);delete b;}}
template<class T> T* ext(napi_env e,napi_value v){T*p=nullptr; if(napi_get_value_external(e,v,(void**)&p)!=napi_ok)return nullptr;return p;}
napi_value fail(napi_env e,const char* what){napi_throw_error(e,nullptr,what);return nullptr;}
napi_value Version(napi_env e,napi_callback_info){return str(e,hie_version());}
napi_value LastError(napi_env e,napi_callback_info){return str(e,hie_last_error());}
napi_value CropOpen(napi_env e,napi_callback_info i){size_t n=2;napi_value a[2];napi_get_cb_info(e,i,&n,a,nullptr,nullptr);std::string p;if(n<1||!getstr(e,a[0],p))return fail(e,"cropOpen(path, threads) expected");auto*h=hie_crop_open(p.c_str(),n>1?geti(e,a[1],2):2);if(!h)return fail(e,hie_last_error());auto*b=new CropBox{h};napi_value v;if(napi_create_external(e,b,fcrop,nullptr,&v)!=napi_ok){fcrop(e,b,nullptr);return fail(e,"cannot create crop handle");}return v;}
napi_value CropCount(napi_env e,napi_callback_info i){size_t n=1;napi_value a[1];napi_get_cb_info(e,i,&n,a,nullptr,nullptr);auto*b=n?ext<CropBox>(e,a[0]):nullptr;napi_value v;napi_create_int32(e,b&&b->p?hie_crop_class_count(b->p):0,&v);return v;}
napi_value CropLabel(napi_env e,napi_callback_info i){size_t n=2;napi_value a[2];napi_get_cb_info(e,i,&n,a,nullptr,nullptr);auto*b=n?ext<CropBox>(e,a[0]):nullptr;int k=n>1?geti(e,a[1],-1):-1;return str(e,b&&b->p&&k>=0?hie_crop_label(b->p,k):"");}
napi_value CropClassify(napi_env e,napi_callback_info i){size_t n=4;napi_value a[4];napi_get_cb_info(e,i,&n,a,nullptr,nullptr);auto*b=n?ext<CropBox>(e,a[0]):nullptr;if(!b||!b->p||n<4)return fail(e,"invalid crop handle/arguments");napi_typedarray_type t;size_t len,off;void*data=nullptr;napi_value ab;if(napi_get_typedarray_info(e,a[1],&t,&len,&data,&ab,&off)!=napi_ok||t!=napi_uint8_array||!data)return fail(e,"RGB must be Uint8Array");int w=geti(e,a[2],0),h=geti(e,a[3],0);if(w<=0||h<=0||len<(size_t)w*h*3)return fail(e,"invalid RGB dimensions");int count=hie_crop_class_count(b->p);std::vector<float> p(count);int got=hie_crop_classify(b->p,(uint8_t*)data,w,h,p.data(),count);if(got<0)return fail(e,hie_last_error());napi_value out;napi_create_array_with_length(e,got,&out);for(int j=0;j<got;j++){napi_value x;napi_create_double(e,p[j],&x);napi_set_element(e,out,j,x);}return out;}
napi_value AsrOpen(napi_env e,napi_callback_info i){size_t n=3;napi_value a[3];napi_get_cb_info(e,i,&n,a,nullptr,nullptr);std::string m,v;if(n<2||!getstr(e,a[0],m)||!getstr(e,a[1],v))return fail(e,"asrOpen(model,vocab,threads)");auto*p=hie_asr_open(m.c_str(),v.c_str(),n>2?geti(e,a[2],2):2);if(!p)return fail(e,hie_last_error());auto*b=new AsrBox{p};napi_value x;napi_create_external(e,b,fasr,nullptr,&x);return x;}
napi_value AsrRun(napi_env e,napi_callback_info i){size_t n=2;napi_value a[2];napi_get_cb_info(e,i,&n,a,nullptr,nullptr);auto*b=n?ext<AsrBox>(e,a[0]):nullptr;if(!b||!b->p||n<2)return fail(e,"invalid ASR handle/audio");napi_typedarray_type t;size_t len,off;void*d=nullptr;napi_value ab;if(napi_get_typedarray_info(e,a[1],&t,&len,&d,&ab,&off)!=napi_ok||t!=napi_int16_array||!d)return fail(e,"audio must be Int16Array at 16 kHz mono");std::vector<char> out(16384);int z=hie_asr_transcribe(b->p,(int16_t*)d,(int)len,out.data(),(int)out.size());if(z<0)return fail(e,hie_last_error());return str(e,out.data());}
napi_value TtsOpen(napi_env e,napi_callback_info i){size_t n=2;napi_value a[2];napi_get_cb_info(e,i,&n,a,nullptr,nullptr);std::string p;if(n<1||!getstr(e,a[0],p))return fail(e,"ttsOpen(directory,threads)");auto*h=hie_tts_open(p.c_str(),n>1?geti(e,a[1],2):2);if(!h)return fail(e,hie_last_error());auto*b=new TtsBox{h};napi_value v;napi_create_external(e,b,ftts,nullptr,&v);return v;}
napi_value TtsSynth(napi_env e,napi_callback_info i){size_t n=4;napi_value a[4];napi_get_cb_info(e,i,&n,a,nullptr,nullptr);auto*b=n?ext<TtsBox>(e,a[0]):nullptr;std::string s;if(!b||!b->p||n<4||!getstr(e,a[1],s))return fail(e,"ttsSynth(handle,text,speaker,steps)");int count=hie_tts_synth(b->p,s.c_str(),geti(e,a[2],2),geti(e,a[3],3),1.0f,0);if(count<0)return fail(e,hie_last_error());napi_value ab,ta;void*dst=nullptr;napi_create_arraybuffer(e,(size_t)count*sizeof(int16_t),&dst,&ab);memcpy(dst,hie_tts_audio(b->p),(size_t)count*sizeof(int16_t));napi_create_typedarray(e,napi_int16_array,count,ab,0,&ta);return ta;}
napi_value TtsRate(napi_env e,napi_callback_info){napi_value v;napi_create_int32(e,hie_tts_sample_rate(),&v);return v;}
napi_value LlmOpen(napi_env e,napi_callback_info i){size_t n=3;napi_value a[3];napi_get_cb_info(e,i,&n,a,nullptr,nullptr);std::string m,t;if(n<2||!getstr(e,a[0],m)||!getstr(e,a[1],t))return fail(e,"llmOpen(model,tokenizer,threads)");auto*p=hie_llm_open(m.c_str(),t.c_str(),n>2?geti(e,a[2],2):2);if(!p)return fail(e,hie_last_error());auto*b=new LlmBox{p};napi_value v;napi_create_external(e,b,fllm,nullptr,&v);return v;}
napi_value LlmGenerate(napi_env e,napi_callback_info i){size_t n=3;napi_value a[3];napi_get_cb_info(e,i,&n,a,nullptr,nullptr);auto*b=n?ext<LlmBox>(e,a[0]):nullptr;std::string sys,user;if(!b||!b->p||n<3||!getstr(e,a[1],sys)||!getstr(e,a[2],user))return fail(e,"llmGenerate(handle,system,user)");std::vector<char> out(32768);int z=hie_llm_generate(b->p,sys.c_str(),user.c_str(),220,out.data(),(int)out.size());if(z<0)return fail(e,hie_last_error());return str(e,out.data());}
// ASR and LLM run off the screen thread. One engine job at a time.
std::mutex gate;
struct Job { std::function<int(std::vector<char>&)> run; std::vector<char> out; int rc=-1; std::string err; napi_deferred d; napi_async_work w; };
napi_value start(napi_env e,Job* j){napi_value promise;napi_create_promise(e,&j->d,&promise);
 napi_create_async_work(e,nullptr,str(e,"hie"),
  [](napi_env,void*p){auto*j=(Job*)p;std::lock_guard<std::mutex> l(gate);j->rc=j->run(j->out);if(j->rc<0){const char*m=hie_last_error();j->err=m?m:"failed";}},
  [](napi_env e,napi_status,void*p){auto*j=(Job*)p;if(j->rc>=0)napi_resolve_deferred(e,j->d,str(e,j->out.data()));else napi_reject_deferred(e,j->d,str(e,j->err.c_str()));napi_delete_async_work(e,j->w);delete j;},
  j,&j->w);napi_queue_async_work(e,j->w);return promise;}
napi_value AsrAsync(napi_env e,napi_callback_info i){size_t n=2;napi_value a[2];napi_get_cb_info(e,i,&n,a,nullptr,nullptr);auto*b=n?ext<AsrBox>(e,a[0]):nullptr;if(!b||!b->p||n<2)return fail(e,"invalid ASR handle/audio");napi_typedarray_type t;size_t len,off;void*d=nullptr;napi_value ab;if(napi_get_typedarray_info(e,a[1],&t,&len,&d,&ab,&off)!=napi_ok||t!=napi_int16_array||!d)return fail(e,"audio must be Int16Array");std::vector<int16_t> pcm((int16_t*)d,(int16_t*)d+len);auto*h=b->p;auto*j=new Job;j->out.assign(16384,0);j->run=[h,pcm](std::vector<char>&o){return hie_asr_transcribe(h,pcm.data(),(int)pcm.size(),o.data(),(int)o.size());};return start(e,j);}
napi_value LlmAsync(napi_env e,napi_callback_info i){size_t n=3;napi_value a[3];napi_get_cb_info(e,i,&n,a,nullptr,nullptr);auto*b=n?ext<LlmBox>(e,a[0]):nullptr;std::string sys,user;if(!b||!b->p||n<3||!getstr(e,a[1],sys)||!getstr(e,a[2],user))return fail(e,"llmGenerateAsync(handle,system,user)");auto*h=b->p;auto*j=new Job;j->out.assign(32768,0);j->run=[h,sys,user](std::vector<char>&o){return hie_llm_generate(h,sys.c_str(),user.c_str(),220,o.data(),(int)o.size());};return start(e,j);}
napi_value Init(napi_env e,napi_value x){napi_property_descriptor p[]={
{"version",0,Version,0,0,0,napi_default,0},{"lastError",0,LastError,0,0,0,napi_default,0},
{"cropOpen",0,CropOpen,0,0,0,napi_default,0},{"cropClassCount",0,CropCount,0,0,0,napi_default,0},{"cropLabel",0,CropLabel,0,0,0,napi_default,0},{"cropClassify",0,CropClassify,0,0,0,napi_default,0},
{"asrOpen",0,AsrOpen,0,0,0,napi_default,0},{"asrTranscribe",0,AsrRun,0,0,0,napi_default,0},
{"ttsOpen",0,TtsOpen,0,0,0,napi_default,0},{"ttsSynthesize",0,TtsSynth,0,0,0,napi_default,0},{"ttsSampleRate",0,TtsRate,0,0,0,napi_default,0},
{"asrTranscribeAsync",0,AsrAsync,0,0,0,napi_default,0},{"llmGenerateAsync",0,LlmAsync,0,0,0,napi_default,0},
{"llmOpen",0,LlmOpen,0,0,0,napi_default,0},{"llmGenerate",0,LlmGenerate,0,0,0,napi_default,0}};napi_define_properties(e,x,sizeof(p)/sizeof(p[0]),p);return x;}
}
extern "C" __attribute__((constructor)) void RegisterHieNativeModule(){napi_module m={1,0,nullptr,Init,"entry",nullptr,{0}};napi_module_register(&m);}
