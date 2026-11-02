import json
import logging
from typing import List, Optional

from datetime import datetime, date

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from core.database import get_db
from services.examflow_file_orders import Examflow_file_ordersService
from dependencies.auth import get_current_user
from schemas.auth import UserResponse

# Set up logging
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/entities/examflow_file_orders", tags=["examflow_file_orders"])


# ---------- Pydantic Schemas ----------
class Examflow_file_ordersData(BaseModel):
    """Entity data schema (for create/update)"""
    project_id: int
    category: str
    file_ids: str


class Examflow_file_ordersUpdateData(BaseModel):
    """Update entity data (partial updates allowed)"""
    project_id: Optional[int] = None
    category: Optional[str] = None
    file_ids: Optional[str] = None


class Examflow_file_ordersResponse(BaseModel):
    """Entity response schema"""
    id: int
    user_id: str
    project_id: int
    category: str
    file_ids: str
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class Examflow_file_ordersListResponse(BaseModel):
    """List response schema"""
    items: List[Examflow_file_ordersResponse]
    total: int
    skip: int
    limit: int


class Examflow_file_ordersBatchCreateRequest(BaseModel):
    """Batch create request"""
    items: List[Examflow_file_ordersData]


class Examflow_file_ordersBatchUpdateItem(BaseModel):
    """Batch update item"""
    id: int
    updates: Examflow_file_ordersUpdateData


class Examflow_file_ordersBatchUpdateRequest(BaseModel):
    """Batch update request"""
    items: List[Examflow_file_ordersBatchUpdateItem]


class Examflow_file_ordersBatchDeleteRequest(BaseModel):
    """Batch delete request"""
    ids: List[int]


# ---------- Routes ----------
@router.get("", response_model=Examflow_file_ordersListResponse)
async def query_examflow_file_orderss(
    query: str = Query(None, description='Query conditions as JSON, e.g. {"id":2} or {"id":{"$gte":2}}'),
    sort: str = Query(None, description="Sort field (prefix with '-' for descending)"),
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(20, ge=1, le=2000, description="Max number of records to return"),
    fields: str = Query(None, description="Comma-separated list of fields to return"),
    current_user: UserResponse = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Query examflow_file_orderss with filtering, sorting, and pagination (user can only see their own records)"""
    logger.debug(f"Querying examflow_file_orderss: query={query}, sort={sort}, skip={skip}, limit={limit}, fields={fields}")
    
    service = Examflow_file_ordersService(db)
    try:
        # Parse query JSON if provided
        query_dict = None
        if query:
            try:
                query_dict = json.loads(query)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Invalid query JSON format")
        
        result = await service.get_list(
            skip=skip, 
            limit=limit,
            query_dict=query_dict,
            sort=sort,
            user_id=str(current_user.id),
        )
        logger.debug(f"Found {result['total']} examflow_file_orderss")
        return result
    except HTTPException:
        raise
    except ValueError as e:
        logger.warning(f"Invalid examflow_file_orders query: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error querying examflow_file_orderss: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/all", response_model=Examflow_file_ordersListResponse)
async def query_examflow_file_orderss_all(
    query: str = Query(None, description='Query conditions as JSON, e.g. {"id":2} or {"id":{"$gte":2}}'),
    sort: str = Query(None, description="Sort field (prefix with '-' for descending)"),
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(20, ge=1, le=2000, description="Max number of records to return"),
    fields: str = Query(None, description="Comma-separated list of fields to return"),
    db: AsyncSession = Depends(get_db),
):
    # Query examflow_file_orderss with filtering, sorting, and pagination without user limitation
    logger.debug(f"Querying examflow_file_orderss: query={query}, sort={sort}, skip={skip}, limit={limit}, fields={fields}")

    service = Examflow_file_ordersService(db)
    try:
        # Parse query JSON if provided
        query_dict = None
        if query:
            try:
                query_dict = json.loads(query)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Invalid query JSON format")

        result = await service.get_list(
            skip=skip,
            limit=limit,
            query_dict=query_dict,
            sort=sort
        )
        logger.debug(f"Found {result['total']} examflow_file_orderss")
        return result
    except HTTPException:
        raise
    except ValueError as e:
        logger.warning(f"Invalid examflow_file_orders query: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error querying examflow_file_orderss: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/{id}", response_model=Examflow_file_ordersResponse)
async def get_examflow_file_orders(
    id: int,
    fields: str = Query(None, description="Comma-separated list of fields to return"),
    current_user: UserResponse = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get a single examflow_file_orders by ID (user can only see their own records)"""
    logger.debug(f"Fetching examflow_file_orders with id: {id}, fields={fields}")
    
    service = Examflow_file_ordersService(db)
    try:
        result = await service.get_by_id(id, user_id=str(current_user.id))
        if not result:
            logger.warning(f"Examflow_file_orders with id {id} not found")
            raise HTTPException(status_code=404, detail="Examflow_file_orders not found")
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching examflow_file_orders {id}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("", response_model=Examflow_file_ordersResponse, status_code=201)
async def create_examflow_file_orders(
    data: Examflow_file_ordersData,
    current_user: UserResponse = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Create a new examflow_file_orders"""
    logger.debug(f"Creating new examflow_file_orders with data: {data}")
    
    service = Examflow_file_ordersService(db)
    try:
        result = await service.create(data.model_dump(), user_id=str(current_user.id))
        if not result:
            raise HTTPException(status_code=400, detail="Failed to create examflow_file_orders")
        
        logger.info(f"Examflow_file_orders created successfully with id: {result.id}")
        return result
    except ValueError as e:
        logger.error(f"Validation error creating examflow_file_orders: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error creating examflow_file_orders: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("/batch", response_model=List[Examflow_file_ordersResponse], status_code=201)
async def create_examflow_file_orderss_batch(
    request: Examflow_file_ordersBatchCreateRequest,
    current_user: UserResponse = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Create multiple examflow_file_orderss in a single request"""
    logger.debug(f"Batch creating {len(request.items)} examflow_file_orderss")
    
    service = Examflow_file_ordersService(db)
    results = []
    
    try:
        for item_data in request.items:
            result = await service.create(item_data.model_dump(), user_id=str(current_user.id))
            if result:
                results.append(result)
        
        logger.info(f"Batch created {len(results)} examflow_file_orderss successfully")
        return results
    except Exception as e:
        await db.rollback()
        logger.error(f"Error in batch create: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Batch create failed: {str(e)}")


@router.put("/batch", response_model=List[Examflow_file_ordersResponse])
async def update_examflow_file_orderss_batch(
    request: Examflow_file_ordersBatchUpdateRequest,
    current_user: UserResponse = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Update multiple examflow_file_orderss in a single request (requires ownership)"""
    logger.debug(f"Batch updating {len(request.items)} examflow_file_orderss")
    
    service = Examflow_file_ordersService(db)
    results = []
    
    try:
        for item in request.items:
            # Only include non-None values for partial updates
            update_dict = {k: v for k, v in item.updates.model_dump().items() if v is not None}
            result = await service.update(item.id, update_dict, user_id=str(current_user.id))
            if result:
                results.append(result)
        
        logger.info(f"Batch updated {len(results)} examflow_file_orderss successfully")
        return results
    except Exception as e:
        await db.rollback()
        logger.error(f"Error in batch update: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Batch update failed: {str(e)}")


@router.put("/{id}", response_model=Examflow_file_ordersResponse)
async def update_examflow_file_orders(
    id: int,
    data: Examflow_file_ordersUpdateData,
    current_user: UserResponse = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Update an existing examflow_file_orders (requires ownership)"""
    logger.debug(f"Updating examflow_file_orders {id} with data: {data}")

    service = Examflow_file_ordersService(db)
    try:
        # Only include non-None values for partial updates
        update_dict = {k: v for k, v in data.model_dump().items() if v is not None}
        result = await service.update(id, update_dict, user_id=str(current_user.id))
        if not result:
            logger.warning(f"Examflow_file_orders with id {id} not found for update")
            raise HTTPException(status_code=404, detail="Examflow_file_orders not found")
        
        logger.info(f"Examflow_file_orders {id} updated successfully")
        return result
    except HTTPException:
        raise
    except ValueError as e:
        logger.error(f"Validation error updating examflow_file_orders {id}: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error updating examflow_file_orders {id}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.delete("/batch")
async def delete_examflow_file_orderss_batch(
    request: Examflow_file_ordersBatchDeleteRequest,
    current_user: UserResponse = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete multiple examflow_file_orderss by their IDs (requires ownership)"""
    logger.debug(f"Batch deleting {len(request.ids)} examflow_file_orderss")
    
    service = Examflow_file_ordersService(db)
    deleted_count = 0
    
    try:
        for item_id in request.ids:
            success = await service.delete(item_id, user_id=str(current_user.id))
            if success:
                deleted_count += 1
        
        logger.info(f"Batch deleted {deleted_count} examflow_file_orderss successfully")
        return {"message": f"Successfully deleted {deleted_count} examflow_file_orderss", "deleted_count": deleted_count}
    except Exception as e:
        await db.rollback()
        logger.error(f"Error in batch delete: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Batch delete failed: {str(e)}")


@router.delete("/{id}")
async def delete_examflow_file_orders(
    id: int,
    current_user: UserResponse = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete a single examflow_file_orders by ID (requires ownership)"""
    logger.debug(f"Deleting examflow_file_orders with id: {id}")
    
    service = Examflow_file_ordersService(db)
    try:
        success = await service.delete(id, user_id=str(current_user.id))
        if not success:
            logger.warning(f"Examflow_file_orders with id {id} not found for deletion")
            raise HTTPException(status_code=404, detail="Examflow_file_orders not found")
        
        logger.info(f"Examflow_file_orders {id} deleted successfully")
        return {"message": "Examflow_file_orders deleted successfully", "id": id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting examflow_file_orders {id}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")