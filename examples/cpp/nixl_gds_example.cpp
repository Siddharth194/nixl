#include <iostream>
#include <thread>
#include <chrono>
#include <cstring>

#include "nixl.h"
#include"test_utils.h"

#define GPU_BUFFER_SIZE 4096

// Change these values to match your etcd setup
const std::string AGENT1_NAME = "GDSAgent1";
const std::string AGENT2_NAME = "GDSAgent2";
const std::string AGENT1_IP = "172.16.192.15";
const std::string AGENT2_IP = "172.16.192.15";

nixl_status_t registerMemory(void** addr, nixlAgent* agent, nixl_reg_dlist_t* dlist, nixl_opt_args_t* extra_params, nixlBackendH* backend, uint8_t pattern)
{
	extra_params->backends.push_back(backend);

	size_t buffer_size=1024;
	*addr = malloc(buffer_size);
	memset(*addr, pattern, buffer_size);
	nixlBlobDesc desc;
	desc.addr = (uintptr_t)(*addr);
	desc.len = buffer_size;
	desc.devId=0;
	dlist->addDesc(desc);
	nixl_status_t status = agent->registerMem(*dlist, extra_params);
	std::cout << "Registered memory " << *addr << " with agent " << agent << std::endl;
	return status;
}

void printParams(const nixl_b_params_t& params, const nixl_mem_list_t& mems)
{
	if(mems.empty())
	{
		std::cout << "Mems: (empty)" << std::endl;
	}
	std::cout << "Mems:" << std::endl;
	for(const auto& elm: mems)
	{
		std::cout << " " << nixlEnumStrings::memTypeStr(elm) << std::endl;
	}

	if(params.empty())
	{
		std::cout << "Parameters: (empty)" << std::endl;
	}
	std::cout << "Parameters:" << std::endl;
	for(const auto& pair: params)
	{
		std::cout << " " << pair.first << " = " << pair.second << std::endl;
	}

}

void runAgent1()
{
}

void runAgent2()
{
}

int main()
{
	std::cout << "=== NIXL CUDA_GDS Transfer Example ===\n";
	nixl_status_t status;
	nixl_status_t ret1, ret2;

	/*******************************nixlAgentConfiguration.
        nixlAgentConfig(const bool use_prog_thread,
                        const bool use_listen_thread = false,
                        const int port = 0,
                        nixl_thread_sync_t sync_mode = nixl_thread_sync_t::NIXL_THREAD_SYNC_DEFAULT,
                        unsigned int num_workers = 1,
                        const uint64_t pthr_delay_us = 0,
                        const uint64_t lthr_delay_us = 100000,
                        const bool capture_telemetry = false,
                        const std::chrono::microseconds &etcd_watch_timeout =
                            std::chrono::microseconds(5000000))
            : useProgThread(use_prog_thread),
              useListenThread(use_listen_thread),
              listenPort(port),
              syncMode(sync_mode),
              captureTelemetry(capture_telemetry),
              pthrDelay(pthr_delay_us),
              lthrDelay(lthr_delay_us),
              etcdWatchTimeout(etcd_watch_timeout) {}
	      */


	//Creating agents.
	/*
	nixlAgentConfig cfg1(true);
	nixlAgentConfig cfg2(true);
	*/
	nixlAgentConfig cfg1(true, true, 55001);
	nixlAgentConfig cfg2(true, true, 55002);
	nixlAgent agent1("GDS_Agent1", cfg1);
	nixlAgent agent2("GDS_Agent2", cfg2);

	//Getting available plugins
	std::vector<nixl_backend_t> plugins;
	ret1 = agent1.getAvailPlugins(plugins);
	if(ret1 !=NIXL_SUCCESS)
		std::cout << "getAvailPlugins failure, error code: " << ret1 << std::endl;
	std::cout << "Available Plugins:\n";
	for(auto p: plugins)
		std::cout << "  -  " << p << "\n";

	//retrieving parameters for CUDA_GDS plugin.
	nixl_b_params_t init1, init2;
	nixl_mem_list_t mems1, mems2;
	ret1=agent1.getPluginParams("GDS", mems1, init1);
	ret2=agent2.getPluginParams("GDS", mems2, init2);
	//getPlugingParams() -> nixlPluginManager::getInstance().getPlugin("GDS")
	//			or
	//			nixlPluginManager::getInstance().loadPlugin("GDS"), params=instance.getBackendOptions(), mems=plugin_handle.getBackendMems()
	if(ret1!=NIXL_SUCCESS)
		std::cout << "getPluginParams agent1 failure, error code: " << ret1 << std::endl;
	if(ret2!=NIXL_SUCCESS)
		std::cout << "getPluginParams agent2 failure, error code: " << ret2 << std::endl;

	std::cout << "\nCUDA_GDS params:\n";
	printParams(init1, mems1);
	printParams(init1, mems1);
	/*
	for(auto& kv: init_params)
	{
		std::cout << "inside the params" << std::endl;
		std::cout << " " << kv.first << " = " << kv.second << "\n";
	}
	*/

	//Creating gds backend.
	nixlBackendH* gds_backend1;
	nixlBackendH* gds_backend2;
	ret1=agent1.createBackend("GDS", init1, gds_backend1);
	if(ret1!=NIXL_SUCCESS)
		std::cout << "createBackend(GDS) agent1 failed, error code: " << ret1 << std::endl;
	ret2=agent2.createBackend("GDS", init1, gds_backend2);
	if(ret2!=NIXL_SUCCESS)
		std::cout << "createBackend(GDS) agent2 failed, error code: " << ret2 << std::endl;
	std::cout << "Created CUDA_GDS backend\n" << std::endl;

	ret1 = agent1.getBackendParams(gds_backend1, mems1, init1);
	if(ret1!=NIXL_SUCCESS)
		std::cout << "getBackendParams(GDS) agent1 failed, error code: " << ret1 << std::endl;
	ret2 = agent2.getBackendParams(gds_backend2, mems2, init2);
	if(ret2!=NIXL_SUCCESS)
		std::cout << "getBackendParams(GDS) agent2 failed, error code: " << ret2 << std::endl;


	std::cout << "Params after init:\n";
	printParams(init1, mems1);
	printParams(init2, mems2);

	void* addr1= nullptr;
	void* addr2= nullptr;
	nixl_reg_dlist_t dlist1(DRAM_SEG);
	nixl_reg_dlist_t dlist2(DRAM_SEG);
	nixl_reg_dlist_t empty_dlist(DRAM_SEG);
	nixl_opt_args_t extra_params1,extra_params2;
	status = registerMemory(&addr1, &agent1, &dlist1, &extra_params1, gds_backend1, 0xAA);
	if(status!=NIXL_SUCCESS)
		std::cout << "Failed to register memory for agent1, error code: " << status << std::endl;
	status = registerMemory(&addr2, &agent2, &dlist2, &extra_params2, gds_backend2, 0x00);
	if(status!=NIXL_SUCCESS)
		std::cout << "Failed to register memory for agent2, error code: " << status << std::endl;

	std::cout << "\n1. Sending local metadata to gds...\n";
	nixl_opt_args_t send_params;
	send_params.ipAddr = AGENT2_IP;
	send_params.port=55002;
	status = agent1.sendLocalMD(&send_params);
	if(status!=NIXL_SUCCESS)
		std::cout << "Failed to send local MD from agent1, error code: " << status << std::endl;
	send_params.ipAddr=AGENT1_IP;
	send_params.port = 55001;
	status = agent2.sendLocalMD(&send_params);
	if(status!=NIXL_SUCCESS)
		std::cout << "Failed to send local MD from agent2, error code: " << status << std::endl;

	std::this_thread::sleep_for(std::chrono::seconds(1));

	std::cout << "\n2. Fetching remote metadata from gds...\n";
	status = agent1.fetchRemoteMD(AGENT2_NAME);
	if(status!=NIXL_SUCCESS)
		std::cout << "Failed to fetch remote MD from agent1 fetch, error code: " << status << std::endl;



	/*
	void* gpu_src = allocGpuMem(GPU_BUFFER_SIZE);
	void* gpu_dst = allocGpuMem(GPU_BUFFER_SIZE);
	nixl_reg_dlist_t src_dlist(VRAM_SEG), dst_dlist(VRAM_SEG);

	nixlBlobDesc src_desc;
	src_desc.addr = (uintptr_t)gpu_src;
	src_desc.len  = GPU_BUFFER_SIZE;
	src_desc.devId = 0;

	nixlBlobDesc dst_desc;
	dst_desc.addr = (uintptr_t)gpu_dst;
	dst_desc.len  = GPU_BUFFER_SIZE;
	dst_desc.devId = 0;

	src_dlist.addDesc(src_desc);
	dst_dlist.addDesc(dst_desc);
	*/
	return 0;
}
